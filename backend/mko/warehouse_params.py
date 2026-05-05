# warehouse_params.py
"""
Загрузка стоимостей хранения, доставки и вместимостей складов.
Привязывается к тем же именам складов, что и forecast_service.
"""
import numpy as np
import pandas as pd


def load_warehouse_params(
    warehouse_names: list[str],
    sku_list:        list[int],
    db_params:       pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Возвращает матрицы C, D и вектор W
    в том же порядке строк/столбцов, что и Q.
    """
    n = len(warehouse_names)
    m = len(sku_list)

    C = np.zeros((n, m))
    D = np.zeros((n, m))
    W = np.zeros(n)

    wh_idx = {wh: i for i, wh in enumerate(warehouse_names)}
    sk_idx = {sk: j for j, sk in enumerate(sku_list)}

    for _, row in db_params.iterrows():
        i = wh_idx.get(row["warehouse"])
        j = sk_idx.get(row["sku"])
        if i is None or j is None:
            continue
        C[i, j] = row["c_storage"]
        D[i, j] = row["d_delivery"]

    capacity_map = (
        db_params[["warehouse", "w_capacity"]]
        .drop_duplicates("warehouse")
        .set_index("warehouse")["w_capacity"]
        .to_dict()
    )
    for wh, i in wh_idx.items():
        W[i] = capacity_map.get(wh, 999_999) 

    return C, D, W


# ── Заглушка для тестов 
def mock_warehouse_params(
    warehouse_names: list[str],
    sku_list:        list[int],
    c_default: float = 2.5,    # руб/шт/день хранения
    d_default: float = 15.0,   # руб/шт доставки
    w_default: int   = 5000,   # штук вместимость
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, m = len(warehouse_names), len(sku_list)
    C = np.full((n, m), c_default)
    D = np.full((n, m), d_default)
    W = np.full(n, w_default)
    return C, D, W