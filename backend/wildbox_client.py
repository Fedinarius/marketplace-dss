"""
wildbox_client.py — асинхронный клиент Wildbox API.

Забирает данные по схеме /wb_dynamic/warehouses/?product_ids=...
и возвращает нормализованный список WarehouseDailyStat.
"""
from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Any

import httpx
from config import settings

log = logging.getLogger(__name__)

EXTRA_FIELDS = (
    "name,price,price_dynamic,old_price,discount,discount_dynamic,"
    "proceeds,proceeds_dynamic,orders,orders_dynamic,ransom,"
    "sales_proceeds,sales,quantity,quantity_dynamic,"
    "in_stock_percent,in_stock_days,out_of_stock_days,"
    "in_stock_orders_avg,in_stock_proceeds,lost_proceeds,"
    "damping_coefficient,damping_coefficient_dynamic,turnover"
)

# ДО (твой текущий код)
def _default_headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {settings.WILDBOX_TOKEN}",
        "Content-Type": "application/json",
        "User-Agent": "marketplace-dss/1.0",
    }


def _default_headers() -> dict[str, str]:
    return {
        "Authorization":   settings.WILDBOX_AUTH_TOKEN,  
        "Accept":          "application/json, text/plain, */*",
        "Accept-Language": "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7",
        "CompanyID":       settings.WILDBOX_COMPANY_ID,
        "UserID":          settings.WILDBOX_USER_ID,
        "Referer":         "https://wildbox.ru/dashboard/search-tops-analysis/formed",
        "Sec-Fetch-Dest":  "empty",
        "Sec-Fetch-Mode":  "cors",
        "Sec-Fetch-Site":  "same-origin",
        "Time-Zone":       "Europe/Moscow",
        "User-Agent":      "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                           "AppleWebKit/537.36 (KHTML, like Gecko) "
                           "Chrome/137.0.0.0 Safari/537.36",
    }


async def fetch_warehouses(
    product_id: int,
    date_from: date,
    date_to: date,
) -> list[dict[str, Any]]:
    """
    Вызывает Wildbox API и возвращает сырой список записей.

    Одна запись ≈ { warehouse_name, stat_date, price, orders, quantity, … }
    Если дата не присутствует в ответе явно, она выводится из структуры ответа.
    """
    params = {
        "product_ids": product_id,
        "date_from":   date_from.isoformat(),
        "date_to":     date_to.isoformat(),
        "extra_fields": EXTRA_FIELDS,
        "limit":       1000,
    }

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(
            settings.WILDBOX_BASE_URL,
            headers=_default_headers(),
            params=params,
        )
        resp.raise_for_status()
        raw: dict = resp.json()

    rows = _normalize(product_id, raw)
    log.info(
        f"[Wildbox] sku={product_id} "
        f"{date_from}→{date_to}: получено {len(rows)} строк"
    )
    return rows


def _normalize(product_id: int, raw) -> list[dict[str, Any]]:
    """
    Реальная структура ответа Wildbox:
    [
      {
        "name": "Коледино",
        "orders": 2,           ← агрегат за период, НЕ используем
        "dynamic": [
          {
            "date": "2025-10-30",
            "quantity": 0,
            "price": 0,
            "orders": 0,
            "proceeds": 0,
            "discount": 0,
            "weighted_price": 0,
            "damping_coefficient": 0
          },
          ...
        ],
        "in_stock_days": ...,   ← агрегат
        "out_of_stock_days":...,← агрегат
        ...
      },
      ...
    ]
    Итерируемся по warehouse["dynamic"] для получения временного ряда.
    """
    rows: list[dict] = []
    items = raw if isinstance(raw, list) else raw.get("results", [])

    for warehouse in items:
        wh_name  = warehouse.get("name", "unknown")
        dynamic  = warehouse.get("dynamic")

        if not dynamic or not isinstance(dynamic, list):
            log.warning(f"  Нет dynamic для склада {wh_name}, пропуск")
            continue

        for day in dynamic:
            date_str = day.get("date")
            if not date_str:
                continue

            oos_raw = warehouse.get("out_of_stock_days")  # агрегат
            qty     = _int(day.get("quantity"))

            rows.append({
                "product_sku":    product_id,
                "warehouse_name": wh_name,
                "stat_date":      date.fromisoformat(date_str),

                # ── Цена / скидка
                "price":            _float(day.get("price")),
                "old_price":        _float(warehouse.get("old_price")),  # агрегат
                "discount":         _float(day.get("discount")),
                "price_dynamic":    None,
                "discount_dynamic": None,

                # ── Выручка
                "proceeds":         _float(day.get("proceeds")),
                "proceeds_dynamic": None,
                "sales_proceeds":   _float(warehouse.get("sales_proceeds")),  # агрегат
                "in_stock_proceeds":_float(warehouse.get("in_stock_proceeds")),
                "lost_proceeds":    _float(warehouse.get("lost_proceeds")),

                # ── Заказы и продажи
                "orders":           _int(day.get("orders")),
                "orders_dynamic":   None,
                "ransom":           _float(warehouse.get("ransom")),
                "sales":            _int(warehouse.get("sales")),

                # ── Остатки
                "quantity":         qty,
                "quantity_dynamic": None,
                "is_oos":           (qty is not None and qty == 0),

                # ── Операционные метрики
                "in_stock_percent":             _float(warehouse.get("in_stock_percent")),
                "in_stock_days":                _float(warehouse.get("in_stock_days")),
                "out_of_stock_days":            _float(oos_raw),
                "in_stock_orders_avg":          _float(warehouse.get("in_stock_orders_avg")),
                "damping_coefficient":          _float(day.get("damping_coefficient")),
                "damping_coefficient_dynamic":  None,
                "turnover":                     _float(warehouse.get("turnover")),
                "weighted_price": _float(day.get("weighted_price")),
            })

    return rows

def _float(v: Any) -> float | None:
    try:
        return float(v) if v is not None else None
    except (TypeError, ValueError):
        return None


def _int(v: Any) -> int | None:
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None
