from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass

from forecasting.forecast_intermittent import (
    fit_croston, fit_tsb, fit_bootstrap, fit_analog,
)
from forecasting.forecast_router import (
    _load_from_db, _prepare_series, _run_warehouse_pipeline,
    classify_group, OOS_MAX_RATIO, MIN_TRAIN_DAYS,
)


@dataclass
class MKOInput:
    """Готовые данные для передачи в WarehouseProblem."""
    Q: np.ndarray              # [n_wh × m_sku] прогнозный спрос (шт)
    C: np.ndarray              # [n_wh × m_sku] стоимость хранения (руб/шт)
    D: np.ndarray              # [n_wh × m_sku] стоимость доставки (руб/шт)
    W: np.ndarray              # [n_wh] вместимость склада (шт)
    P: int                     # суммарный товар у продавца
    warehouse_names: list[str]
    sku_list: list[int]
    warehouse_groups: dict[str, str]   # {склад: "A"/"B"/"C"/"D"}
    skipped: dict              # {sku: причина}


def _forecast_warehouse(
    group: str,
    ts: pd.Series,
    horizon: int,
    all_series: dict[str, pd.Series],
) -> float:
    """Возвращает суммарный прогноз на горизонт для склада любой группы."""
    if group == "B":
        fc = (fit_croston(ts, horizon) + fit_tsb(ts, horizon)) / 2
    elif group == "C":
        fc = fit_bootstrap(ts, horizon)
    elif group == "D":
        fc = fit_analog(ts, all_series, horizon)
    else:
        raise ValueError(f"Неизвестная группа: {group}")
    return float(fc.sum())


def build_Q_matrix(
    sku_rows: dict[int, list[dict]],
    horizon: int = 28,
    testdays: int = 21,
    oos_threshold: float = OOS_MAX_RATIO,
    min_days: int = MIN_TRAIN_DAYS,
) -> tuple[pd.DataFrame, dict[str, str], dict]:
    """
    Запускает forecast pipeline для каждого SKU по всем группам.

    Возвращает:
      df_Q              — DataFrame [warehouse × sku], суммарный прогноз
      warehouse_groups  — {склад: группа} (для первого встреченного SKU)
      skipped           — {sku: reason} для пропущенных
    """
    records: dict[str, dict] = {}       
    warehouse_groups: dict[str, str] = {}
    skipped: dict = {}

    for sku, raw_rows in sku_rows.items():
        if not raw_rows:
            skipped[sku] = "Нет строк в raw_rows"
            continue

        df = pd.DataFrame(raw_rows)
        df["stat_date"] = pd.to_datetime(df["stat_date"])
        df = df.rename(columns={"stat_date": "date",
                                  "warehouse_name": "warehouse"})

        ts_pool: dict[str, pd.Series] = {}
        group_map: dict[str, str] = {}

        for wh, g in df.groupby("warehouse"):
            ts, _ = _prepare_series(g)
            oos_ratio  = float(g["is_oos"].mean())
            clean_days = int((~g["is_oos"]).sum())
            zero_ratio = float((ts == 0).mean())
            grp = classify_group(
                oos_ratio, clean_days, len(ts), zero_ratio,
                oos_threshold=oos_threshold, min_days=min_days,
            )
            ts_pool[wh]   = ts
            group_map[wh] = grp

        if not group_map:
            skipped[sku] = "Нет складов после группировки"
            continue

        # Группа A — через полный пайплайн (SARIMA/Prophet/Naive)
        group_a_whs = [wh for wh, g in group_map.items() if g == "A"]
        a_results: dict[str, float] = {}
        for wh in group_a_whs:
            try:
                outcome = _run_warehouse_pipeline(
                    df[df["warehouse"] == wh].copy(),
                    wh, testdays, horizon, ["sarima", "naive"],
                )
                bm = outcome["best_model"]
                a_results[wh] = float(sum(outcome["models"][bm]["forecast_future"]))
            except Exception as e:
                group_map[wh] = "B"   
                ts_pool[wh]   = ts_pool[wh]  

        # Группы B, C, D — специализированные методы
        ab_series = {k: v for k, v in ts_pool.items()
                     if group_map[k] in ("A", "B")}

        for wh, grp in group_map.items():
            if wh in a_results:
                fc_sum = a_results[wh]
            else:
                try:
                    fc_sum = _forecast_warehouse(grp, ts_pool[wh], horizon, ab_series)
                except Exception:
                    fc_sum = 0.0

            if wh not in records:
                records[wh] = {}
            records[wh][sku] = fc_sum

            warehouse_groups.setdefault(wh, grp)

    if not records:
        return pd.DataFrame(), {}, skipped

    df_Q = pd.DataFrame(records).T.fillna(0.0)
    df_Q.index.name   = "warehouse"
    df_Q.columns.name = "sku"

    return df_Q, warehouse_groups, skipped