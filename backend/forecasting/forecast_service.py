from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller
from prophet import Prophet
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings("ignore")
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Конфигурация
# ─────────────────────────────────────────────────────────────────────────────

GROUP_A_OOS_MAX     = 0.30   # OOS-доля не выше 30%
GROUP_A_MIN_DAYS    = 30     # чистых (не-OOS) дней минимум
SARIMA_MAX_P        = 2      # перебор p ∈ [0..SARIMA_MAX_P]
SARIMA_MAX_Q        = 2      # перебор q ∈ [0..SARIMA_MAX_Q]
SARIMA_SEASONAL     = (1, 1, 1, 7)   # фиксированная сезонность
PROPHET_CP_SCALE    = 0.05

RU_HOLIDAYS = pd.DataFrame(
    {
        "holiday": [
            "Новый год",             "Новый год",
            "Рождество",             "День защитника",
            "Международный женский день", "Праздник весны и труда",
            "День победы",           "День России",
            "День народного единства",
            "Новый год",             "Новый год",
            "Рождество",             "День защитника",
            "Международный женский день", "Праздник весны и труда",
            "День победы",           "День России",
            "День народного единства",
        ],
        "ds": pd.to_datetime(
            [
                "2025-01-01", "2025-01-02", "2025-01-07", "2025-02-23",
                "2025-03-08", "2025-05-01", "2025-05-09", "2025-06-12",
                "2025-11-04",
                "2026-01-01", "2026-01-02", "2026-01-07", "2026-02-23",
                "2026-03-09", "2026-05-01", "2026-05-11", "2026-06-12",
                "2026-11-04",
            ]
        ),
        "lower_window": 0,
        "upper_window": 1,
    }
)


# ─────────────────────────────────────────────────────────────────────────────
# Датаклассы результатов
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ForecastMetrics:
    mae:  float
    rmse: float
    mase: float
    bias: float


@dataclass
class ForecastPoint:
    date:        str           # "YYYY-MM-DD"
    orders_hist: Optional[float]   # историческое значение (None = будущее)
    orders_pred: float             # прогноз
    is_future:   bool


@dataclass
class WarehouseResult:
    warehouse:     str
    model_used:    str           # "sarima" | "prophet" | "naive"
    total_forecast: float        # сумма прогноза на горизонт
    metrics:       ForecastMetrics
    series:        list[ForecastPoint]   # история + тест + будущее
    oos_ratio:     float
    train_days:    int
    test_days:     int


@dataclass
class ForecastResponse:
    sku:        int
    horizon:    int
    test_days:  int
    warehouses: list[WarehouseResult] = field(default_factory=list)
    skipped:    list[dict]            = field(default_factory=list)


# ─────────────────────────────────────────────────────────────────────────────
# Вспомогательные функции
# ─────────────────────────────────────────────────────────────────────────────

def _prepare_series(
    g: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    """
    Строим полный дневной индекс, OOS-дни → NaN → линейная интерполяция.
    Возвращает (orders_series, discount_series).
    """
    g = g.sort_values("stat_date").copy()
    g["stat_date"] = pd.to_datetime(g["stat_date"])
    g = g.set_index("stat_date")

    full_idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
    orders   = g["orders"].astype(float).reindex(full_idx)
    discount = g["discount"].astype(float).reindex(full_idx).fillna(0.0)
    is_oos   = g["is_oos"].reindex(full_idx).fillna(True)

    orders[is_oos] = np.nan
    orders = orders.interpolate(method="time", limit_direction="both")
    orders = orders.clip(lower=0.0)

    return orders, discount


def _check_stationarity(series: pd.Series) -> tuple[bool, float]:
    """ADF-тест. Возвращает (is_stationary, p_value)."""
    try:
        result  = adfuller(series.dropna(), maxlag=10, autolag="AIC")
        p_value = float(result[1])
        return p_value < 0.05, p_value
    except Exception:
        return True, 1.0


def _compute_metrics(
    y_true:  np.ndarray,
    y_pred:  np.ndarray,
    y_train: np.ndarray,
    period:  int = 7,
) -> ForecastMetrics:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae_  = float(mean_absolute_error(y_true, y_pred))
    rmse_ = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    bias_ = float(np.mean(y_pred - y_true))

    naive_errors = np.abs(np.diff(y_train, n=period))
    scale        = naive_errors.mean() + 1e-9
    mase_        = float(np.mean(np.abs(y_true - y_pred)) / scale)

    return ForecastMetrics(
        mae=round(mae_, 3), rmse=round(rmse_, 3),
        mase=round(mase_, 3), bias=round(bias_, 3),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Модели
# ─────────────────────────────────────────────────────────────────────────────

def _fit_sarima(
    train:   pd.Series,
    horizon: int,
    d:       int = 0,
) -> tuple[np.ndarray, str]:
    """
    Автоподбор SARIMA(p,d,q)(1,1,1)_7 по минимальному AIC.
    Возвращает (forecast_array, order_label).
    """
    best_aic   = np.inf
    best_model = None
    best_label = "sarima(1,d,1)"

    for p in range(SARIMA_MAX_P + 1):
        for q in range(SARIMA_MAX_Q + 1):
            try:
                m = SARIMAX(
                    train,
                    order=(p, d, q),
                    seasonal_order=SARIMA_SEASONAL,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                    freq="D",
                ).fit(disp=False)
                if m.aic < best_aic:
                    best_aic   = m.aic
                    best_model = m
                    best_label = f"SARIMA({p},{d},{q})(1,1,1)_7"
            except Exception:
                continue

    if best_model is None:
        raise RuntimeError("SARIMA: ни одна модель не сошлась")

    log.info(f"    SARIMA best={best_label}  AIC={best_aic:.1f}")
    fc = np.clip(best_model.forecast(steps=horizon), 0, None)
    return fc, best_label


def _fit_prophet(
    train:    pd.Series,
    discount: pd.Series,
    horizon:  int,
) -> np.ndarray:
    """Prophet с регрессором скидки и российскими праздниками."""
    df_train = pd.DataFrame({
        "ds":       train.index,
        "y":        train.values,
        "discount": discount.reindex(train.index).fillna(0).values,
    })

    m = Prophet(
        seasonality_mode="additive",
        yearly_seasonality=False,
        weekly_seasonality=True,
        daily_seasonality=False,
        holidays=RU_HOLIDAYS,
        changepoint_prior_scale=PROPHET_CP_SCALE,
    )
    m.add_regressor("discount")
    m.fit(df_train)

    future_dates = pd.date_range(
        train.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"
    )
    df_future = pd.DataFrame({
        "ds":       future_dates,
        "discount": np.zeros(horizon),
    })
    fc = m.predict(df_future)["yhat"].values
    return np.clip(fc, 0, None)


def _naive_forecast(train: pd.Series, horizon: int) -> np.ndarray:
    """Сезонный наивный прогноз: lag = 7."""
    fc = []
    for i in range(horizon):
        idx = len(train) - 7 + (i % 7)
        idx = max(0, min(idx, len(train) - 1))
        fc.append(max(0.0, float(train.iloc[idx])))
    return np.array(fc)


# ─────────────────────────────────────────────────────────────────────────────
# Основной метод одного склада
# ─────────────────────────────────────────────────────────────────────────────

def _run_warehouse(
    warehouse_name: str,
    rows:           list[dict],
    test_days:      int,
    horizon:        int,
) -> WarehouseResult:
    g        = pd.DataFrame(rows)
    ts, disc = _prepare_series(g)

    train = ts.iloc[:-test_days]
    test  = ts.iloc[-test_days:]

    is_stationary, p_val = _check_stationarity(train)
    d = 0 if is_stationary else 1
    log.info(
        f"  [{warehouse_name}] ADF p={p_val:.4f}, d={d}  "
        f"train={len(train)}d  test={len(test)}d"
    )

    # ── SARIMA
    try:
        sarima_test_fc, sarima_label = _fit_sarima(train, horizon=len(test), d=d)
        sarima_fut_fc, _             = _fit_sarima(ts,    horizon=horizon,   d=d)
        sarima_metrics = _compute_metrics(test.values, sarima_test_fc, train.values)
        sarima_ok = True
    except Exception as e:
        log.warning(f"  [{warehouse_name}] SARIMA failed: {e}")
        sarima_ok      = False
        sarima_label   = "sarima"
        sarima_metrics = ForecastMetrics(mae=999, rmse=999, mase=999, bias=999)

    # ── Prophet
    try:
        prophet_test_fc = _fit_prophet(train, disc, len(test))
        prophet_fut_fc  = _fit_prophet(ts,    disc, horizon)
        prophet_metrics = _compute_metrics(test.values, prophet_test_fc, train.values)
        prophet_ok = True
    except Exception as e:
        log.warning(f"  [{warehouse_name}] Prophet failed: {e}")
        prophet_ok      = False
        prophet_metrics = ForecastMetrics(mae=999, rmse=999, mase=999, bias=999)

    # ── Naive
    naive_test_fc = _naive_forecast(train, len(test))
    naive_fut_fc  = _naive_forecast(ts,    horizon)
    naive_metrics = _compute_metrics(test.values, naive_test_fc, train.values)

    # ── Выбор лучшей модели по MASE на test
    candidates: list[tuple[str, ForecastMetrics, np.ndarray]] = []
    if sarima_ok:
        candidates.append(("sarima", sarima_metrics, sarima_fut_fc))
    if prophet_ok:
        candidates.append(("prophet", prophet_metrics, prophet_fut_fc))
    candidates.append(("naive", naive_metrics, naive_fut_fc))

    best_name, best_metrics, best_fut_fc = min(candidates, key=lambda x: x[1].mase)
    log.info(
        f"  [{warehouse_name}] best={best_name}  "
        f"MAE={best_metrics.mae}  RMSE={best_metrics.rmse}  "
        f"MASE={best_metrics.mase}  Bias={best_metrics.bias:+.3f}"
    )

    # ── Сборка временного ряда для фронтенда
    # Берём лучший test-прогноз для отображения
    best_test_fc = (
        sarima_test_fc if best_name == "sarima"
        else (prophet_test_fc if best_name == "prophet"
              else naive_test_fc)
    )

    series: list[ForecastPoint] = []

    # История (train) — только последние 60 дней, чтобы не перегружать UI
    train_plot = train.iloc[-60:]
    for dt, val in train_plot.items():
        series.append(ForecastPoint(
            date=dt.strftime("%Y-%m-%d"),
            orders_hist=round(float(val), 2),
            orders_pred=round(float(val), 2),
            is_future=False,
        ))

    # Test-период (совмещаем факт и прогноз)
    for dt, fact, pred in zip(test.index, test.values, best_test_fc):
        series.append(ForecastPoint(
            date=dt.strftime("%Y-%m-%d"),
            orders_hist=round(float(fact), 2),
            orders_pred=round(float(pred), 2),
            is_future=False,
        ))

    # Будущее (только прогноз)
    future_idx = pd.date_range(
        ts.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"
    )
    for dt, pred in zip(future_idx, best_fut_fc):
        series.append(ForecastPoint(
            date=dt.strftime("%Y-%m-%d"),
            orders_hist=None,
            orders_pred=round(float(pred), 2),
            is_future=True,
        ))

    oos_ratio = float(g["is_oos"].mean()) if "is_oos" in g.columns else 0.0

    return WarehouseResult(
        warehouse=warehouse_name,
        model_used=best_name,
        total_forecast=round(float(best_fut_fc.sum()), 2),
        metrics=best_metrics,
        series=series,
        oos_ratio=round(oos_ratio, 3),
        train_days=len(train),
        test_days=len(test),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Публичный API
# ─────────────────────────────────────────────────────────────────────────────

def run_forecast_pipeline(
    sku:       int,
    raw_rows:  list[dict],   
    horizon:   int  = 28,
    test_days: int  = 21,
    oos_max:   float = GROUP_A_OOS_MAX,
    min_days:  int   = GROUP_A_MIN_DAYS,
) -> ForecastResponse:

    response = ForecastResponse(sku=sku, horizon=horizon, test_days=test_days)

    if not raw_rows:
        log.warning(f"SKU {sku}: нет данных в БД")
        return response

    df = pd.DataFrame(raw_rows)
    df["stat_date"] = pd.to_datetime(df["stat_date"])

    for wh_name, g in df.groupby("warehouse_name"):
        oos_ratio  = g["is_oos"].mean()
        clean_days = int((~g["is_oos"]).sum())

        if oos_ratio >= oos_max:
            msg = f"OOS={oos_ratio:.1%} ≥ {oos_max:.0%}"
            log.info(f"  ⏭  Пропуск {wh_name}: {msg}")
            response.skipped.append({"warehouse": wh_name, "reason": msg})
            continue

        if clean_days < min_days:
            msg = f"clean_days={clean_days} < {min_days}"
            log.info(f"  ⏭  Пропуск {wh_name}: {msg}")
            response.skipped.append({"warehouse": wh_name, "reason": msg})
            continue

        total_days = len(g)
        if total_days <= test_days + 14:
            msg = f"Недостаточно данных: {total_days} дней (нужно > {test_days + 14})"
            log.info(f"  ⏭  Пропуск {wh_name}: {msg}")
            response.skipped.append({"warehouse": wh_name, "reason": msg})
            continue

        log.info(f"\n{'─'*55}\n  ✅ Группа A: {wh_name}")
        try:
            result = _run_warehouse(
                warehouse_name=str(wh_name),
                rows=g.to_dict("records"),
                test_days=test_days,
                horizon=horizon,
            )
            response.warehouses.append(result)
        except Exception as exc:
            log.error(f"  ❌ Ошибка на складе {wh_name}: {exc}", exc_info=True)
            response.skipped.append({"warehouse": wh_name, "reason": str(exc)})

    return response
