from __future__ import annotations

import asyncio
import logging
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller

from database import get_db
from models import Product, Warehouse, WarehouseDaily  

warnings.filterwarnings("ignore")
log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/forecast", tags=["forecast"])

# ═══════════════════════════════════════════════════════════════
# Константы
# ═══════════════════════════════════════════════════════════════

OOS_MAX_RATIO   = 0.30   # Группа A: OOS-доля < 30 %
MIN_TRAIN_DAYS  = 42     # минимум 6 недель чистых данных для SARIMA
SEASONAL_PERIOD = 7      # недельная сезонность

RU_HOLIDAYS: list[str] = [
    "2024-01-01","2024-01-02","2024-01-03","2024-01-04","2024-01-05",
    "2024-01-07","2024-01-08","2024-02-23","2024-03-08","2024-04-29",
    "2024-04-30","2024-05-01","2024-05-09","2024-05-10","2024-06-12",
    "2024-11-04",
    "2025-01-01","2025-01-02","2025-01-03","2025-01-06","2025-01-07",
    "2025-01-08","2025-02-24","2025-03-10","2025-04-30","2025-05-01",
    "2025-05-02","2025-05-08","2025-05-09","2025-06-12","2025-06-13",
    "2025-11-03","2025-11-04","2025-12-31",
    "2026-01-01","2026-01-02","2026-01-07","2026-01-08","2026-01-09",
    "2026-02-23","2026-03-09","2026-05-01","2026-05-08","2026-05-11",
    "2026-06-12","2026-11-04","2026-12-31",
]

# ═══════════════════════════════════════════════════════════════
# Pydantic схемы
# ═══════════════════════════════════════════════════════════════

class ForecastRequest(BaseModel):
    sku:           str   = Field(..., description="Артикул WB (строка, как в БД)")
    test_days:     int   = Field(14, ge=7,  le=60,  description="Hold-out окно (дней)")
    horizon:       int   = Field(28, ge=7,  le=90,  description="Горизонт прогноза (дней)")
    oos_threshold: float = Field(OOS_MAX_RATIO, ge=0.0, le=1.0,
                                 description="Макс. OOS-доля для Группы A")
    models: list[str] = Field(
        default=["sarima", "prophet", "naive"],
        description="Модели для запуска: sarima | prophet | naive"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "sku": "40004625",
                "test_days": 14,
                "horizon": 28,
                "oos_threshold": 0.30,
                "models": ["sarima", "prophet", "naive"],
            }
        }
    }


class ModelMetrics(BaseModel):
    MAE: float
    RMSE: float
    MASE: float
    Bias: float


class ModelResult(BaseModel):
    metrics:          ModelMetrics
    forecast_test:    list[float]   # прогноз на hold-out период
    forecast_future:  list[float]   # прогноз на horizon дней вперёд
    dates_future:     list[str]     # ISO-даты будущего горизонта



class WarehouseResult(BaseModel):
    warehouse: str
    group: str                    #  A / B / C / D
    oos_ratio: float
    zero_ratio: float             # доля нулевых дней (не OOS)
    dates_train: list[str]
    dates_test: list[str]
    actual_train: list[float]
    actual_test: list[float]
    models: dict[str, ModelResult]
    best_model: str
    warnings: list[str]

class ForecastResponse(BaseModel):
    sku: str
    test_days: int
    horizon: int
    requested_at: str
    group_a_count: int
    group_counts: dict[str, int]  # {"A": 3, "B": 2, "C": 1, "D": 0}
    results: list[WarehouseResult]
    skipped: list[dict]


# ═══════════════════════════════════════════════════════════════
# Загрузка данных из БД 
# ═══════════════════════════════════════════════════════════════

async def _load_from_db(db: AsyncSession, sku: str) -> pd.DataFrame:
    """
    JOIN: warehouse_daily → products → warehouses
    Возвращает DataFrame с колонками:
        date, warehouse, orders, quantity, discount, is_oos
    """
    q = (
        select(
            WarehouseDaily.date,
            WarehouseDaily.orders,
            WarehouseDaily.quantity,
            WarehouseDaily.discount,
            WarehouseDaily.is_oos,
            Warehouse.name.label("warehouse"),
        )
        .join(Product,   WarehouseDaily.product_id   == Product.id)
        .join(Warehouse, WarehouseDaily.warehouse_id == Warehouse.id)
        .where(Product.sku == sku)
        .order_by(Warehouse.name, WarehouseDaily.date)
    )

    result = await db.execute(q)
    rows   = result.all()

    if not rows:
        raise HTTPException(
            status_code=404,
            detail=(
                f"SKU «{sku}» не найден в БД. "
                "Сначала загрузите данные через POST /api/data/fetch"
            ),
        )

    df = pd.DataFrame(rows, columns=["date", "orders", "quantity", "discount",
                                      "is_oos", "warehouse"])
    df["date"]     = pd.to_datetime(df["date"])
    df["orders"]   = pd.to_numeric(df["orders"],   errors="coerce").fillna(0).astype(int)
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0).astype(int)
    df["discount"] = (
        pd.to_numeric(df["discount"], errors="coerce")
        .fillna(0.0)
        .clip(0, 100)
        .div(100)
    )
    df["is_oos"] = df["is_oos"].astype(bool)

    log.info(
        f"[forecast] SKU={sku}: загружено {len(df)} строк, "
        f"{df['warehouse'].nunique()} склад(ов)"
    )
    return df


# ═══════════════════════════════════════════════════════════════
# CPU-bound функции (запускаются в ProcessPoolExecutor)
# ═══════════════════════════════════════════════════════════════

def _prepare_series(g: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """
    Строит непрерывный дневной ряд заказов:
      - пропущенные даты и OOS-дни → NaN
      - интерполяция по времени
      - clip(lower=0)
    Также возвращает ряд скидки (уже нормированный [0..1]).
    """
    g = g.sort_values("date").set_index("date")
    full_idx = pd.date_range(g.index.min(), g.index.max(), freq="D")

    ts: pd.Series = g["orders"].astype(float).reindex(full_idx)
    is_oos: pd.Series = g["is_oos"].reindex(full_idx).fillna(True)
    ts[is_oos] = np.nan

    ts = ts.interpolate(method="time", limit_direction="both")
    ts = ts.clip(lower=0).fillna(0)

    discount: pd.Series = (
        g["discount"].astype(float)
        .reindex(full_idx)
        .fillna(0.0)
        .clip(0, 1)
    )
    return ts, discount


def _adf_test(ts: pd.Series) -> tuple[bool, float]:
    """ADF-тест Дикки–Фуллера. Возвращает (стационарен, p-value)."""
    result  = adfuller(ts.dropna(), autolag="AIC")
    p_value = float(result[1])
    return p_value < 0.05, p_value


def _metrics(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray) -> dict:
    mae  = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    bias = float(np.mean(y_pred - y_true))

    naive_err = np.abs(np.diff(y_train, n=SEASONAL_PERIOD))
    scale     = float(naive_err.mean()) if naive_err.size > 0 else 1.0
    mase      = mae / max(scale, 1e-9)

    return {
        "MAE":  round(mae,  3),
        "RMSE": round(rmse, 3),
        "MASE": round(mase, 3),
        "Bias": round(bias, 3),
    }


# ──────────────────────────── SARIMA ─────────────────────────────

def _fit_sarima(
    train:   pd.Series,
    test:    pd.Series,
    horizon: int,
    d:       int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Grid-search SARIMA(p,d,q)(1,1,1)₇.
    p, q ∈ {0,1,2}, лучший вариант выбирается по AIC.
    Возвращает: fc_test, fc_future, metrics.
    """
    best_aic = np.inf
    best_fit = None

    for p in range(3):
        for q in range(3):
            try:
                fit = SARIMAX(
                    train,
                    order=(p, d, q),
                    seasonal_order=(1, 1, 1, SEASONAL_PERIOD),
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                    freq="D",
                ).fit(disp=False, maxiter=200)
                if fit.aic < best_aic:
                    best_aic = fit.aic
                    best_fit = fit
            except Exception:
                continue

    if best_fit is None:
        return np.zeros(len(test)), np.zeros(horizon), {}

    fc_test   = np.clip(best_fit.forecast(len(test)).values, 0, None)
    # Добавляем тестовые наблюдения в модель и прогнозируем вперёд
    fc_future = np.clip(
        best_fit.append(test, refit=False).forecast(horizon).values,
        0, None,
    )
    metrics = _metrics(test.values, fc_test, train.values)
    return fc_test, fc_future, metrics


# ──────────────────────────── Prophet ────────────────────────────

def _fit_prophet(
    train:          pd.Series,
    test:           pd.Series,
    discount_train: pd.Series,
    discount_test:  pd.Series,
    horizon:        int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Prophet с регрессором скидки и российскими праздниками.
    """
    try:
        from prophet import Prophet
    except ImportError:
        return np.zeros(len(test)), np.zeros(horizon), {}

    holidays = pd.DataFrame({
        "holiday":      "ru_holiday",
        "ds":           pd.to_datetime(RU_HOLIDAYS),
        "lower_window": 0,
        "upper_window": 1,
    })

    df_train = pd.DataFrame({
        "ds":       train.index,
        "y":        train.values,
        "discount": discount_train.reindex(train.index).fillna(0).values,
    })

    m = Prophet(
        seasonality_mode="additive",
        yearly_seasonality=False,
        weekly_seasonality=True,
        daily_seasonality=False,
        holidays=holidays,
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10.0,
        holidays_prior_scale=10.0,
    )
    m.add_regressor("discount")
    m.fit(df_train)

    # Прогноз на test-период
    df_test = pd.DataFrame({
        "ds":       test.index,
        "discount": discount_test.reindex(test.index).fillna(0).values,
    })
    fc_test = np.clip(m.predict(df_test)["yhat"].values, 0, None)

    # Прогноз на будущий горизонт
    future_dates = pd.date_range(
        test.index[-1] + timedelta(days=1), periods=horizon, freq="D"
    )
    df_future = pd.DataFrame({
        "ds":       future_dates,
        "discount": np.zeros(horizon),
    })
    fc_future = np.clip(m.predict(df_future)["yhat"].values, 0, None)

    metrics = _metrics(test.values, fc_test, train.values)
    return fc_test, fc_future, metrics


# ──────────────────────────── Naive seasonal ─────────────────────

def _naive_seasonal(
    train: pd.Series, test: pd.Series, horizon: int
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Наивный прогноз: повторяем значение из прошлого (lag = 7)."""
    combined = np.concatenate([train.values, test.values])

    def _shift(src: np.ndarray, length: int, offset: int) -> np.ndarray:
        out = np.empty(length)
        for i in range(length):
            idx = offset + i - SEASONAL_PERIOD
            out[i] = max(0.0, float(src[idx]) if idx >= 0 else 0.0)
        return out

    fc_test   = _shift(train.values, len(test),   len(train.values))
    fc_future = _shift(combined,      horizon,     len(combined))
    metrics   = _metrics(test.values, fc_test, train.values)
    return fc_test, fc_future, metrics


# ═══════════════════════════════════════════════════════════════
# Pipeline одного склада (sync → executor)
# ═══════════════════════════════════════════════════════════════

def _run_warehouse_pipeline(
    g:          pd.DataFrame,
    warehouse:  str,
    test_days:  int,
    horizon:    int,
    run_models: list[str],
) -> dict[str, Any]:
    warns: list[str] = []

    ts, discount = _prepare_series(g)

    if len(ts) < test_days + MIN_TRAIN_DAYS:
        raise ValueError(
            f"Недостаточно данных: {len(ts)} дней "
            f"(нужно минимум {test_days + MIN_TRAIN_DAYS})"
        )

    train      = ts.iloc[:-test_days]
    test       = ts.iloc[-test_days:]
    disc_train = discount.iloc[:-test_days]
    disc_test  = discount.iloc[-test_days:]

    stationary, p_adf = _adf_test(train)
    d = 0 if stationary else 1
    if not stationary:
        warns.append(f"ADF p={p_adf:.3f}: ряд нестационарен, применяется d=1")

    # ── Запуск моделей ──────────────────────────────────────────
    model_results: dict[str, dict] = {}

    if "sarima" in run_models:
        try:
            fc_t, fc_f, met = _fit_sarima(train, test, horizon, d)
            if met:
                model_results["sarima"] = {
                    "metrics":         met,
                    "forecast_test":   fc_t.tolist(),
                    "forecast_future": fc_f.tolist(),
                    "dates_future": [
                        (test.index[-1] + timedelta(days=i + 1)).date().isoformat()
                        for i in range(horizon)
                    ],
                }
            else:
                warns.append("SARIMA: не удалось подобрать модель (все p,q упали с ошибкой)")
        except Exception as e:
            warns.append(f"SARIMA error: {e}")

    if "prophet" in run_models:
        try:
            fc_t, fc_f, met = _fit_prophet(
                train, test, disc_train, disc_test, horizon
            )
            model_results["prophet"] = {
                "metrics":         met,
                "forecast_test":   fc_t.tolist(),
                "forecast_future": fc_f.tolist(),
                "dates_future": [
                    (test.index[-1] + timedelta(days=i + 1)).date().isoformat()
                    for i in range(horizon)
                ],
            }
        except Exception as e:
            warns.append(f"Prophet error: {e}")

    if "naive" in run_models:
        try:
            fc_t, fc_f, met = _naive_seasonal(train, test, horizon)
            model_results["naive"] = {
                "metrics":         met,
                "forecast_test":   fc_t.tolist(),
                "forecast_future": fc_f.tolist(),
                "dates_future": [
                    (test.index[-1] + timedelta(days=i + 1)).date().isoformat()
                    for i in range(horizon)
                ],
            }
        except Exception as e:
            warns.append(f"Naive error: {e}")

    if not model_results:
        raise ValueError("Все модели завершились с ошибкой")

    # Лучшая модель по MASE
    best_model = min(
        model_results,
        key=lambda k: model_results[k]["metrics"].get("MASE", 9999),
    )

    oos_ratio = float(g["is_oos"].mean())

    return {
        "warehouse":    warehouse,
        "oos_ratio":    round(oos_ratio, 4),
        "dates_train":  [d.date().isoformat() for d in train.index],
        "dates_test":   [d.date().isoformat() for d in test.index],
        "actual_train": [round(float(v), 2) for v in train.values],
        "actual_test":  [round(float(v), 2) for v in test.values],
        "models":       model_results,
        "best_model":   best_model,
        "warnings":     warns,
    }


# ═══════════════════════════════════════════════════════════════
# Роут
# ═══════════════════════════════════════════════════════════════

@router.post(
    "/run",
    response_model=ForecastResponse,
    summary="Запустить pipeline прогнозирования по всем складам (A/B/C/D)",
)
async def run_forecast(
    req: ForecastRequest,
    db: AsyncSession = Depends(get_db),
):
    from forecasting.forecast_intermittent import fit_croston, fit_tsb, fit_bootstrap, fit_analog

    df = await _load_from_db(db, req.sku)

    # ── Классификация всех складов ──────────────────────────────
    warehouse_groups: dict[str, str] = {}
    warehouse_ts:     dict[str, pd.Series] = {}  # пул для группы D

    for wh, g in df.groupby("warehouse"):
        ts, _ = _prepare_series(g)
        oos_ratio  = float(g["is_oos"].mean())
        clean_days = int((~g["is_oos"]).sum())
        total_days = len(ts)
        zero_ratio = float((ts == 0).mean())

        group = classify_group(
            oos_ratio, clean_days, total_days, zero_ratio,
            oos_threshold=req.oos_threshold,
        )
        warehouse_groups[wh] = group
        warehouse_ts[wh] = ts
        log.info(f"  [{wh}] → Группа {group} | OOS={oos_ratio:.1%} zero={zero_ratio:.1%}")

    # ── Группа A — параллельный пайплайн ───────────────────────
    group_a_warehouses = [wh for wh, g in warehouse_groups.items() if g == "A"]

    loop = asyncio.get_event_loop()
    executor = ProcessPoolExecutor(max_workers=min(max(len(group_a_warehouses), 1), 4))
    tasks = [
        loop.run_in_executor(
            executor,
            _run_warehouse_pipeline,
            df[df["warehouse"] == wh].copy(),
            wh,
            req.test_days,
            req.horizon,
            req.models,
        )
        for wh in group_a_warehouses
    ]
    done_a = await asyncio.gather(*tasks, return_exceptions=True)
    executor.shutdown(wait=False)

    # ── Сборка результатов ──────────────────────────────────────
    results: list[WarehouseResult] = []
    skipped: list[dict] = []
    group_counts = {"A": 0, "B": 0, "C": 0, "D": 0}

    # Группа A
    for wh, outcome in zip(group_a_warehouses, done_a):
        if isinstance(outcome, Exception):
            log.error(f"  ❌ [{wh}] A-pipeline error: {outcome}")
            skipped.append({"warehouse": wh, "group": "A", "reason": str(outcome)})
            continue

        models_pydantic = {
            name: ModelResult(
                metrics=ModelMetrics(**mr["metrics"]),
                forecast_test=mr["forecast_test"],
                forecast_future=mr["forecast_future"],
                dates_future=mr["dates_future"],
            )
            for name, mr in outcome["models"].items()
        }
        g_raw = df[df["warehouse"] == wh]
        ts_wh = warehouse_ts[wh]
        results.append(WarehouseResult(
            **{**outcome,
               "group": "A",
               "zero_ratio": round(float((ts_wh == 0).mean()), 4),
               "models": models_pydantic}
        ))
        group_counts["A"] += 1

    # Группы B, C, D
    for wh, group in warehouse_groups.items():
        if group == "A":
            continue

        ts = warehouse_ts[wh]
        g_raw = df[df["warehouse"] == wh]
        oos_ratio  = float(g_raw["is_oos"].mean())
        zero_ratio = float((ts == 0).mean())

        try:
            if group == "B":
                fc_croston = fit_croston(ts, req.horizon)
                fc_tsb     = fit_tsb(ts, req.horizon)
                fc_future  = (fc_croston + fc_tsb) / 2
                model_name = "tsb+croston"

            elif group == "C":
                fc_future  = fit_bootstrap(ts, req.horizon)
                model_name = "bootstrap"

            else:  # D
                other_series = {
                    k: v for k, v in warehouse_ts.items()
                    if k != wh and warehouse_groups[k] in ("A", "B")
                }
                fc_future  = fit_analog(ts, other_series, req.horizon)
                model_name = "analog"

            raw = _make_simple_result(
                warehouse=wh,
                group=group,
                ts=ts,
                fc_future=fc_future,
                horizon=req.horizon,
                oos_ratio=oos_ratio,
                zero_ratio=zero_ratio,
                model_name=model_name,
            )
            models_pydantic = {
                name: ModelResult(
                    metrics=ModelMetrics(**mr["metrics"]),
                    forecast_test=mr["forecast_test"],
                    forecast_future=mr["forecast_future"],
                    dates_future=mr["dates_future"],
                )
                for name, mr in raw["models"].items()
            }
            results.append(WarehouseResult(**{**raw, "models": models_pydantic}))
            group_counts[group] += 1

        except Exception as exc:
            log.error(f"  ❌ [{wh}] Группа {group} error: {exc}")
            skipped.append({"warehouse": wh, "group": group, "reason": str(exc)})

    if not results:
        raise HTTPException(
            status_code=500,
            detail={"message": "Pipeline завершился с ошибками на всех складах.", "skipped": skipped},
        )

    return ForecastResponse(
        sku=req.sku,
        test_days=req.test_days,
        horizon=req.horizon,
        requested_at=pd.Timestamp.now().isoformat(timespec="seconds"),
        group_a_count=group_counts["A"],
        group_counts=group_counts,
        results=results,
        skipped=skipped,
    )

# ═══════════════════════════════════════════════════════════════
# Классификация групп
# ═══════════════════════════════════════════════════════════════

def classify_group(
    oos_ratio: float,
    clean_days: int,
    total_days: int,
    zero_ratio: float,
    oos_threshold: float = OOS_MAX_RATIO,
    min_days: int = MIN_TRAIN_DAYS,
) -> str:
    """
    A — достаточно чистых данных, мало OOS
    B — длинная история, но спрос прерывистый (много нулей не из OOS)
    C — короткая история, но есть хоть что-то
    D — почти нет данных (холодный старт)
    """
    if oos_ratio < oos_threshold and clean_days >= min_days:
        return "A"
    if total_days >= min_days and zero_ratio >= 0.70:
        return "B"
    if total_days >= 14:
        return "C"
    return "D"


def _make_simple_result(
    warehouse: str,
    group: str,
    ts: pd.Series,
    fc_future: np.ndarray,
    horizon: int,
    oos_ratio: float,
    zero_ratio: float,
    model_name: str,
) -> dict:
    """
    Упаковывает прогноз групп B/C/D в формат WarehouseResult.
    Так как hold-out для них не имеет смысла, test = последние min(14, len) дней,
    метрики считаются условно (MAE/RMSE по повтору константного прогноза).
    """
    test_days = min(14, len(ts) // 4)
    train = ts.iloc[:-test_days] if test_days > 0 and len(ts) > test_days else ts
    test  = ts.iloc[-test_days:] if test_days > 0 and len(ts) > test_days else ts.iloc[-1:]

    fc_test = np.full(len(test), fc_future[0])  # константный прогноз на test

    mae  = float(np.mean(np.abs(test.values - fc_test)))
    rmse = float(np.sqrt(np.mean((test.values - fc_test) ** 2)))
    bias = float(np.mean(fc_test - test.values))
    naive_err = np.abs(np.diff(train.values, n=1))
    scale = float(naive_err.mean()) if naive_err.size > 0 else 1.0
    mase = mae / max(scale, 1e-9)

    last_test_date = test.index[-1]
    future_dates = [
        (last_test_date + timedelta(days=i + 1)).date().isoformat()
        for i in range(horizon)
    ]

    return {
        "warehouse": warehouse,
        "group": group,
        "oos_ratio": round(oos_ratio, 4),
        "zero_ratio": round(zero_ratio, 4),
        "dates_train": [d.date().isoformat() for d in train.index],
        "dates_test":  [d.date().isoformat() for d in test.index],
        "actual_train": [round(float(v), 2) for v in train.values],
        "actual_test":  [round(float(v), 2) for v in test.values],
        "models": {
            model_name: {
                "metrics": {
                    "MAE": round(mae, 3),
                    "RMSE": round(rmse, 3),
                    "MASE": round(mase, 3),
                    "Bias": round(bias, 3),
                },
                "forecast_test": fc_test.tolist(),
                "forecast_future": fc_future.tolist(),
                "dates_future": future_dates,
            }
        },
        "best_model": model_name,
        "warnings": [f"Группа {group}: применён упрощённый метод прогнозирования"],
    }