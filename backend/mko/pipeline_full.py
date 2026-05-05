# pipeline_full.py
from mko_builder import build_mko_input
from mko_problem import WarehouseProblemV3
from mko_runner import run_mko
from topsis import topsis


def full_pipeline(
    sku_rows:  dict[int, list[dict]],
    P:         int,
    weights:   list[float] = [1/3, 1/3, 1/3],
    horizon:   int = 28,
    pop_size:  int = 100,
    n_gen:     int = 200,
) -> dict:
    """
    Полный пайплайн: исторические данные → прогноз → МКО → решение.

    Возвращает:
      best_X      — матрица размещения [n_wh × m_sku]
      pareto_F    — все решения Парето-фронта
      mko_input   — входные параметры (для отладки)
    """
    # 1. Прогноз → Q, C, D, W
    mko_input = build_mko_input(sku_rows, P, horizon)

    print(f"Склады: {mko_input.warehouse_names}")
    print(f"SKU:    {mko_input.sku_list}")
    print(f"Q (суммарный спрос):\n{mko_input.Q}")
    print(f"Пропущено: {mko_input.skipped}")

    # 2. МКО → Парето-фронт
    result = run_mko(
        C=mko_input.C, D=mko_input.D,
        Q=mko_input.Q.astype(float),
        W=mko_input.W, P=mko_input.P,
        pop_size=pop_size, n_gen=n_gen,
    )

    # 3. TOPSIS → лучшее решение
    best_idx = topsis(result["pareto_F"], weights)
    best_X   = result["pareto_X"][best_idx].reshape(
        len(mko_input.warehouse_names),
        len(mko_input.sku_list)
    )

    # 4. Оборачиваем в DataFrame для читаемости
    import pandas as pd
    best_df = pd.DataFrame(
        best_X,
        index=mko_input.warehouse_names,
        columns=mko_input.sku_list,
    )
    best_df.index.name   = "warehouse"
    best_df.columns.name = "sku"

    print("\n✓ Лучшее решение (TOPSIS):")
    print(best_df)

    return {
        "best_allocation": best_df,  
        "pareto_F":        result["pareto_F"],
        "pareto_X":        result["pareto_X"],
        "mko_input":       mko_input,
    }