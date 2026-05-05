# mko_router.py
from __future__ import annotations
import logging
import asyncio
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, model_validator
from sqlalchemy.ext.asyncio import AsyncSession

from database import get_db
from forecasting.forecast_router import _run_warehouse_pipeline, _load_from_db
from mko.mko_problem import WarehouseProblemV3
from mko.mko_runner import run_mko_raw
from mko.topsis import topsis

from forecasting.forecast_intermittent import (
    fit_croston, fit_tsb, fit_bootstrap, fit_analog,
)
from forecasting.forecast_router import (
    _prepare_series, classify_group, OOS_MAX_RATIO, MIN_TRAIN_DAYS,
)


log    = logging.getLogger(__name__)
router = APIRouter(prefix="/api/mko", tags=["mko"])

OOS_MAX  = 0.30
MIN_DAYS = 42


# ── Pydantic-схемы ────────────────────────────────────────────────

class MKORequest(BaseModel):
    sku_list:   list[str]       = Field(..., description="Список артикулов WB")
    p_per_sku:  dict[str, int]  = Field(
        ...,
        description=(
            "Запас у продавца по каждому SKU отдельно. "
            "Пример: {\\\"40004625\\\": 800, \\\"215380836\\\": 200}"
        ),
    )
    horizon:    int         = Field(28,   ge=7,   le=90)
    testdays:   int         = Field(21,   ge=7,   le=60)
    alpha:      float       = Field(0.20, ge=0.0, le=1.0,
                                    description="Мин. доля покрытия спроса по складу")
    weights:    list[float] = Field(default_factory=lambda: [1/3, 1/3, 1/3],
                                    description="Веса TOPSIS [w_f1, w_f2, w_f3]")
    pop_size:   int         = Field(100,  ge=20,  le=500)
    n_gen:      int         = Field(200,  ge=50,  le=1000)
    c_storage:  float       = Field(2.5)
    d_delivery: float       = Field(15.0)
    w_capacity: int         = Field(5000)

    @model_validator(mode="after")
    def check_sku_keys(self):
        missing = [s for s in self.sku_list if s not in self.p_per_sku]
        if missing:
            raise ValueError(
                f"p_per_sku не содержит значения для SKU: {missing}. "
                "Укажите запас для каждого артикула."
            )
        return self

    model_config = {
        "json_schema_extra": {
            "example": {
                "sku_list":  ["40004625", "215380836"],
                "p_per_sku": {"40004625": 800, "215380836": 200},
                "horizon":   28,
                "testdays":  21,
                "alpha":     0.20,
                "weights":   [0.33, 0.34, 0.33],
                "pop_size":  100,
                "n_gen":     200,
            }
        }
    }


class AllocationRow(BaseModel):
    warehouse:    str
    region_id:    int
    allocations:  dict[str, int]
    total:        int
    demand:       int
    coverage_pct: float


class ParetoPoint(BaseModel):
    f1: float
    f2: float
    f3: float


class MKOResponse(BaseModel):
    status:          str
    sku_list:        list[str]
    warehouse_names: list[str]
    best_f1:         float
    best_f2:         float
    best_f3:         float
    pareto_size:     int
    pareto_front:    list[ParetoPoint]
    allocation:      list[AllocationRow]
    skipped_sku:     dict[str, str]
    warnings:        list[str]


# ── Эндпоинт ─────────────────────────────────────────────────────

@router.post("/run", response_model=MKOResponse,
             summary="МКО: прогноз → NSGA-II → TOPSIS → матрица размещения")
async def run_mko_endpoint(req: MKORequest, db: AsyncSession = Depends(get_db)):
    warns:       list[str]               = []
    skipped_sku: dict[str, str]          = {}
    Q_dict:      dict[str, dict[str, float]] = {}

    # ── 1. Прогноз для каждого SKU ───────────────────────────────
    global_ts_pool: dict[str, dict[str, pd.Series]] = {}  # {sku: {wh: ts}}

    for sku in req.sku_list:
        try:
            df = await _load_from_db(db, sku)
        except HTTPException:
            skipped_sku[sku] = "Нет данных в БД"
            continue

        ts_pool: dict[str, pd.Series]  = {}
        group_map: dict[str, str]       = {}

        for wh, g in df.groupby("warehouse"):
            ts, _ = _prepare_series(g)
            oos_ratio  = float(g["is_oos"].mean())
            clean_days = int((~g["is_oos"]).sum())
            zero_ratio = float((ts == 0).mean())
            grp = classify_group(
                oos_ratio, clean_days, len(ts), zero_ratio,
                oos_threshold=req.oos_threshold if hasattr(req, "oos_threshold") else OOS_MAX_RATIO,
            )
            ts_pool[wh]   = ts
            group_map[wh] = grp

        if not group_map:
            skipped_sku[sku] = "Нет складов"
            continue

        global_ts_pool[sku] = ts_pool

        # Группа A — параллельный пайплайн
        group_a = [wh for wh, g in group_map.items() if g == "A"]
        loop     = asyncio.get_event_loop()
        executor = ProcessPoolExecutor(max_workers=min(max(len(group_a), 1), 4))
        tasks    = [
            loop.run_in_executor(
                executor, _run_warehouse_pipeline,
                df[df["warehouse"] == wh].copy(),
                wh, req.testdays, req.horizon, ["sarima", "naive"],
            )
            for wh in group_a
        ]
        done_a = await asyncio.gather(*tasks, return_exceptions=True)
        executor.shutdown(wait=False)

        ab_series = {k: v for k, v in ts_pool.items()
                    if group_map[k] in ("A", "B")}

        for wh in list(group_map.keys()):
            grp = group_map[wh]
            ts  = ts_pool[wh]

            if grp == "A" and wh in group_a:
                idx     = group_a.index(wh)
                outcome = done_a[idx]
                if isinstance(outcome, Exception):
                    warns.append(f"SKU {sku} / {wh} (A): {outcome} → деградация до B")
                    grp = "B"
                else:
                    bm     = outcome["best_model"]
                    fc_sum = float(sum(outcome["models"][bm]["forecast_future"]))
                    Q_dict.setdefault(wh, {})[sku] = fc_sum
                    continue

            # Группы B / C / D (или деградация из A)
            try:
                if grp == "B":
                    fc = (fit_croston(ts, req.horizon) + fit_tsb(ts, req.horizon)) / 2
                elif grp == "C":
                    fc = fit_bootstrap(ts, req.horizon)
                else:  # D
                    fc = fit_analog(ts, ab_series, req.horizon)

                Q_dict.setdefault(wh, {})[sku] = float(fc.sum())
            except Exception as e:
                warns.append(f"SKU {sku} / {wh} (группа {grp}): {e}")

    if not Q_dict:
        raise HTTPException(422, "Прогноз не построен ни для одного склада / SKU")
    

    # ── 2. Сборка матриц ──────────────────────────────────────────
    from sqlalchemy import select
    from models import Warehouse as WhModel

    # Сначала определяем имена складов и SKU
    warehouse_names = sorted(Q_dict.keys())
    sku_clean       = [s for s in req.sku_list if s not in skipped_sku]
    n_wh, m_sku     = len(warehouse_names), len(sku_clean)

    # Теперь запрашиваем регионы (warehouse_names уже определён)
    wh_q = await db.execute(
        select(WhModel.name, WhModel.region_id)
        .where(WhModel.name.in_(warehouse_names))
    )
    region_lookup: dict[str, int] = {row.name: row.region_id for row in wh_q.all()}
    region_ids = np.array([
        region_lookup.get(wh, 99) for wh in warehouse_names
    ], dtype=int)

    # Матрицы
    Q = np.array([
        [Q_dict.get(wh, {}).get(sku, 0.0) for sku in sku_clean]
        for wh in warehouse_names
    ], dtype=float)

    C = np.full((n_wh, m_sku), req.c_storage)
    D = np.full((n_wh, m_sku), req.d_delivery)
    W = np.full(n_wh, float(req.w_capacity))

    # ── 3. P_vec — запас по каждому SKU ─────────────────────────
    P_vec = np.array([float(req.p_per_sku[sku]) for sku in sku_clean])

    # Предупреждения о нулевом запасе
    for j, sku in enumerate(sku_clean):
        if P_vec[j] == 0:
            warns.append(f"SKU {sku}: запас P=0, товар не будет размещён")

    # ── 4. Проверка feasibility alpha ────────────────────────────
    min_required = float((Q.sum(axis=1) * req.alpha).sum())
    P_total      = float(P_vec.sum())
    if min_required > P_total:
        raise HTTPException(422, {
            "message": (
                f"Ограничение alpha={req.alpha} невыполнимо: "
                f"нужно ≥{min_required:.0f} шт суммарно, "
                f"доступно {P_total:.0f} шт. "
                "Уменьшите alpha или увеличьте запас."
            ),
            "min_required": round(min_required, 1),
            "P_total":      round(P_total, 1),
        })

    # ── 5. NSGA-II ────────────────────────────────────────────────
    log.info(
        f"МКО: {n_wh}×{m_sku} | P_vec={P_vec.tolist()} "
        f"alpha={req.alpha} pop={req.pop_size} gen={req.n_gen}"
    )

    problem = WarehouseProblemV3(C, D, Q, W, P_vec, region_ids=region_ids,horizon=req.horizon, alpha=req.alpha)
    result  = await asyncio.get_event_loop().run_in_executor(
        None, run_mko_raw, problem, req.pop_size, req.n_gen
    )
    
    if result.X is None or len(result.X) == 0:
        raise HTTPException(500, "NSGA-II не вернул ни одного решения")

    # ── 6. TOPSIS ─────────────────────────────────────────────────
    w = list(req.weights)
    if len(w) != 3:
        w = [1/3, 1/3, 1/3]
    s = sum(w)
    if abs(s - 1.0) > 0.01:
        warns.append("Сумма весов TOPSIS ≠ 1, нормализуем автоматически")
        w = [x / s for x in w]

    best_idx       = topsis(result.F, w)
    X_best         = result.X[best_idx].reshape(n_wh, m_sku)
    f1, f2, f3_neg = result.F[best_idx]

    # ── 7. Парето-фронт (f3 хранится как -локальность → +) ──────
    pareto_front = [
        ParetoPoint(
            f1=round(float(row[0]), 2),
            f2=round(float(row[1]), 2),
            f3=round(float(-row[2]), 4),
        )
        for row in result.F
    ]

    # ── 8. Матрица размещения ─────────────────────────────────────
    allocation = []
    for i, wh in enumerate(warehouse_names):
        row_alloc = {sku: int(X_best[i, j]) for j, sku in enumerate(sku_clean)}
        total     = int(X_best[i].sum())
        demand    = int(Q[i].sum())
        cov       = round(total / demand * 100, 1) if demand > 0 else 0.0
        allocation.append(AllocationRow(
            warehouse    = wh,
            region_id    = int(region_ids[i]),
            allocations  = row_alloc,
            total        = total,
            demand       = demand,
            coverage_pct = cov,
        ))

    return MKOResponse(
        status          = "ok",
        sku_list        = sku_clean,
        warehouse_names = warehouse_names,
        best_f1         = round(float(f1),      2),
        best_f2         = round(float(f2),       2),
        best_f3         = round(float(-f3_neg),  4),
        pareto_size     = len(result.X),
        pareto_front    = pareto_front,
        allocation      = allocation,
        skipped_sku     = skipped_sku,
        warnings        = warns,
    )