# topsis.py
from __future__ import annotations
import numpy as np


def topsis(F: np.ndarray, weights: list[float]) -> int:
    """
    TOPSIS по матрице значений F (n_solutions × n_obj).
    weights — список весов, сумма = 1.
    Возвращает индекс лучшего решения.

    Примечание: f3 в задаче хранится как отрицательное число (минимизируем -f3).
    Перед вызовом topsis F уже содержит реальные знаки [f1, f2, f3_neg].
    """
    F  = np.array(F, dtype=float)
    w  = np.array(weights, dtype=float)
    w  = w / w.sum()

    norms = np.sqrt((F ** 2).sum(axis=0))
    norms[norms == 0] = 1.0
    R = F / norms

    V = R * w

    ideal      = V.min(axis=0)
    anti_ideal = V.max(axis=0)

    d_pos = np.sqrt(((V - ideal)      ** 2).sum(axis=1))
    d_neg = np.sqrt(((V - anti_ideal) ** 2).sum(axis=1))

    with np.errstate(divide="ignore", invalid="ignore"):
        score = np.where(
            (d_pos + d_neg) == 0,
            0.0,
            d_neg / (d_pos + d_neg),
        )

    return int(np.argmax(score))