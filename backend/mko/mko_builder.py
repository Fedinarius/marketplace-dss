# mko_builder.py
from forecast_adapter import build_Q_matrix
from warehouse_params import load_warehouse_params, mock_warehouse_params
from mko_problem import MKOInput
import pandas as pd
import numpy as np

def build_mko_input(
    sku_rows:   dict[int, list[dict]],
    P:          int,
    horizon:    int = 28,
    testdays:   int = 21,
    db_params:  "pd.DataFrame | None" = None,  
) -> MKOInput:

    df_Q, skipped = build_Q_matrix(sku_rows, horizon, testdays)

    warehouse_names = list(df_Q.index)
    sku_list        = list(df_Q.columns)
    Q = df_Q.values.astype(float)

    if db_params is not None:
        C, D, W = load_warehouse_params(warehouse_names, sku_list, db_params)
    else:
        C, D, W = mock_warehouse_params(warehouse_names, sku_list)

    total_demand = Q.sum()
    if P < total_demand * 0.5:
        import warnings
        warnings.warn(
            f"P={P} шт значительно меньше суммарного прогноза {total_demand:.0f} шт. "
            "Дефицит будет высоким."
        )

    return MKOInput(
        Q=np.round(Q).astype(int),
        C=C, D=D, W=W, P=P,
        warehouse_names=warehouse_names,
        sku_list=sku_list,
        skipped=skipped,
    )