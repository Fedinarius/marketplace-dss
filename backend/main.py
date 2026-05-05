"""
main.py — FastAPI-приложение.

Маршруты:
  POST /api/data/fetch          — скачать данные из Wildbox и сохранить в БД
  GET  /api/data/skus           — список загруженных SKU
  GET  /api/data/warehouses     — склады по SKU
  GET  /api/data/stats          — временной ряд (фильтры: sku, dates, warehouse)
  GET  /api/health              — healthcheck
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from datetime import date, timedelta

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from config import settings
from crud import (
    get_stats_for_sku,
    list_skus,
    list_warehouses_for_sku,
    upsert_daily_stats,
)
from database import Base, engine, get_db
from wildbox_client import fetch_warehouses
from forecasting.forecast_router import router as forecast_router
from mko.mko_router import router as mko_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Startup / shutdown
# ──────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    log.info("✅ Таблицы созданы / проверены")
    yield
    await engine.dispose()


app = FastAPI(
    title="Marketplace DSS API",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(forecast_router)
app.include_router(mko_router)  

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ──────────────────────────────────────────────
# Схемы запросов / ответов
# ──────────────────────────────────────────────

class FetchRequest(BaseModel):
    product_id: int = Field(..., gt=0, description="Артикул WB (product_id)")
    date_from:  date = Field(
        default_factory=lambda: date.today() - timedelta(days=settings.DEFAULT_FETCH_DAYS),
        description="Начало диапазона (по умолчанию: сегодня − 30 дней)"
    )
    date_to:    date = Field(
        default_factory=date.today,
        description="Конец диапазона (по умолчанию: сегодня)"
    )

    model_config = {"json_schema_extra": {"example": {"product_id": 40004625}}}


class FetchResponse(BaseModel):
    product_id: int
    date_from:  date
    date_to:    date
    total:    int
    inserted: int
    skipped:  int
    message:  str


# ──────────────────────────────────────────────
# Маршруты
# ──────────────────────────────────────────────

@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.post("/api/data/fetch", response_model=FetchResponse)
async def fetch_and_save(
    req: FetchRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    1. Запрашивает Wildbox API.
    2. Нормализует ответ.
    3. Сохраняет в БД (дубли игнорируются через ON CONFLICT DO NOTHING).
    """
    if req.date_from > req.date_to:
        raise HTTPException(400, "date_from не может быть позже date_to")

    try:
        rows = await fetch_warehouses(req.product_id, req.date_from, req.date_to)
    except Exception as exc:
        log.error(f"Wildbox API error: {exc}")
        raise HTTPException(502, f"Ошибка Wildbox API: {exc}")

    stats = await upsert_daily_stats(db, rows)

    return FetchResponse(
        product_id=req.product_id,
        date_from=req.date_from,
        date_to=req.date_to,
        **stats,
        message=(
            f"Загружено {stats['inserted']} новых строк; "
            f"пропущено дублей: {stats['skipped']}"
        ),
    )


@app.get("/api/data/skus")
async def get_skus(db: AsyncSession = Depends(get_db)):
    """Список артикулов, уже имеющихся в БД."""
    return {"skus": await list_skus(db)}


@app.get("/api/data/warehouses")
async def get_warehouses(
    sku: int = Query(..., description="Артикул WB"),
    db: AsyncSession = Depends(get_db),
):
    """Список складов по артикулу."""
    return {"warehouses": await list_warehouses_for_sku(db, sku)}


@app.get("/api/data/stats")
async def get_stats(
    sku:       int         = Query(...),
    date_from: str | None  = Query(None),
    date_to:   str | None  = Query(None),
    warehouse: str | None  = Query(None),
    db: AsyncSession = Depends(get_db),
):
    """
    Временной ряд (product_sku × склад × дата).
    Используется фронтендом для таблицы предпросмотра.
    """
    rows = await get_stats_for_sku(db, sku, date_from, date_to, warehouse)
    return {"count": len(rows), "rows": rows}


# ──────────────────────────────────────────────
# Статика (фронтенд)
# ──────────────────────────────────────────────
try:
    app.mount(
        "/",
        StaticFiles(directory="../frontend", html=True),
        name="frontend",
    )
except RuntimeError:
    pass 
