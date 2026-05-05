from __future__ import annotations

import logging
from typing import Any
from datetime import date

from sqlalchemy import select, func
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from models import Product, Warehouse, WarehouseDaily

log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# Справочники
# ──────────────────────────────────────────────────────────────

async def get_or_create_product(db: AsyncSession, sku: str, name: str | None = None) -> int:
    """Возвращает products.id, создаёт запись если не существует."""
    result = await db.execute(select(Product).where(Product.sku == str(sku)))
    product = result.scalars().first()
    if product:
        return product.id

    stmt = (
        pg_insert(Product)
        .values(sku=str(sku), name=name)
        .on_conflict_do_update(
            index_elements=["sku"],
            set_={"name": name} if name else {"sku": str(sku)},  
        )
        .returning(Product.id)
    )
    result = await db.execute(stmt)
    await db.flush()
    return result.scalar_one()


async def get_or_create_warehouse(db: AsyncSession, name: str) -> int:
    """Возвращает warehouses.id, создаёт запись если не существует."""
    result = await db.execute(select(Warehouse).where(Warehouse.name == name))
    warehouse = result.scalars().first()
    if warehouse:
        return warehouse.id

    stmt = (
        pg_insert(Warehouse)
        .values(name=name)
        .on_conflict_do_nothing(index_elements=["name"])
        .returning(Warehouse.id)
    )
    result = await db.execute(stmt)
    await db.flush()
    row = result.fetchone()

    if row is None:
        result = await db.execute(select(Warehouse).where(Warehouse.name == name))
        row = result.scalars().first()
        return row.id

    return row[0]


# ──────────────────────────────────────────────────────────────
# Основной апсерт
# ──────────────────────────────────────────────────────────────

async def upsert_daily_stats(
    db: AsyncSession,
    rows: list[dict[str, Any]],       
    product_name: str | None = None,
) -> dict[str, int]:
    """
    Сохраняет / обновляет строки в warehouse_daily.

    Каждая запись rows содержит:
        product_sku    : int/str  — артикул WB
        warehouse_name : str      — название склада
        stat_date      : date     — дата
        orders, quantity, price, discount, proceeds, weighted_price, is_oos

    При конфликте (product_id, warehouse_id, date) — обновляет все поля.
    Возвращает {"inserted": N, "skipped": M, "total": K}.
    """
    if not rows:
        return {"inserted": 0, "skipped": 0, "total": 0}

    product_id = await get_or_create_product(
        db,
        sku=rows[0]["product_sku"],
        name=product_name, 
    )

    wh_cache: dict[str, int] = {}
    for r in rows:
        wh = r["warehouse_name"]
        if wh not in wh_cache:
            wh_cache[wh] = await get_or_create_warehouse(db, wh)

    db_rows = [
        {
            "product_id":    product_id,
            "warehouse_id":  wh_cache[r["warehouse_name"]],
            "date":          r["stat_date"],
            "orders":        r.get("orders"),
            "quantity":      r.get("quantity"),
            "price":         r.get("price"),
            "discount":      r.get("discount"),
            "proceeds":      r.get("proceeds"),
            "weighted_price": r.get("weighted_price"),
            "is_oos":        r.get("is_oos"),
        }
        for r in rows
    ]

    ins = pg_insert(WarehouseDaily)
    stmt = ins.values(db_rows).on_conflict_do_update(
        index_elements=["product_id", "warehouse_id", "date"],
        set_={
            "orders":         ins.excluded.orders,
            "quantity":       ins.excluded.quantity,
            "price":          ins.excluded.price,
            "discount":       ins.excluded.discount,
            "proceeds":       ins.excluded.proceeds,
            "weighted_price": ins.excluded.weighted_price,
            "is_oos":         ins.excluded.is_oos,
        },
    )

    result = await db.execute(stmt)
    await db.commit()

    affected = result.rowcount
    total    = len(db_rows)
    log.info(
        f"[CRUD] warehouse_daily: total={total}, affected={affected} "
        f"(product_id={product_id}, складов={len(wh_cache)})"
    )
    return {"inserted": affected, "skipped": total - affected, "total": total}


async def get_stats_for_sku(
    db: AsyncSession,
    sku: int | str,
    date_from: str | None = None,
    date_to:   str | None = None,
    warehouse: str | None = None,
) -> list[dict]:
    """
    Возвращает временной ряд для заданного SKU.
    JOIN products + warehouses для получения имён.
    """
    q = (
        select(WarehouseDaily, Product.sku, Warehouse.name.label("warehouse_name"))
        .join(Product,   WarehouseDaily.product_id   == Product.id)
        .join(Warehouse, WarehouseDaily.warehouse_id == Warehouse.id)
        .where(Product.sku == str(sku))
    )
    if date_from:
        q = q.where(WarehouseDaily.date >= date.fromisoformat(date_from))
    if date_to:
        q = q.where(WarehouseDaily.date <= date.fromisoformat(date_to))
    if warehouse:
        q = q.where(Warehouse.name == warehouse)
    q = q.order_by(Warehouse.name, WarehouseDaily.date)

    result = await db.execute(q)
    return [_row_to_dict(row) for row in result.all()]


async def list_warehouses_for_sku(db: AsyncSession, sku: int | str) -> list[str]:
    q = (
        select(Warehouse.name)
        .join(WarehouseDaily, WarehouseDaily.warehouse_id == Warehouse.id)
        .join(Product,        WarehouseDaily.product_id   == Product.id)
        .where(Product.sku == str(sku))
        .distinct()
        .order_by(Warehouse.name)
    )
    result = await db.execute(q)
    return [r[0] for r in result.all()]


async def list_skus(db: AsyncSession) -> list[str]:
    q = select(Product.sku).order_by(Product.sku)
    result = await db.execute(q)
    return [r[0] for r in result.all()]


def _row_to_dict(row) -> dict:
    wd: WarehouseDaily = row[0]
    return {
        "stat_date":      wd.date.isoformat(),
        "product_sku":    row.sku,
        "warehouse_name": row.warehouse_name,

        "orders":         wd.orders,
        "quantity":       wd.quantity,
        "price":          float(wd.price)          if wd.price          is not None else None,
        "discount":       float(wd.discount)       if wd.discount       is not None else None,
        "proceeds":       float(wd.proceeds)       if wd.proceeds       is not None else None,
        "weighted_price": float(wd.weighted_price) if wd.weighted_price is not None else None,
        "is_oos":         wd.is_oos,

        "sales":              None,
        "in_stock_percent":   None,
        "turnover":           None,
        "lost_proceeds":      None,
        "damping_coefficient": None,
    }