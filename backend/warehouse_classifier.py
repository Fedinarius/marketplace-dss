from dataclasses import dataclass
import numpy as np
import pandas as pd

@dataclass
class WarehouseGroup:
    name: str           # имя склада
    group: str          # A / B / C / D
    oos_ratio: float
    zero_ratio: float   # доля нулевых заказов (не OOS!)
    cv2: float          # квадрат коэффициента вариации (CV²)
    clean_days: int
    reason: str         # почему попал в эту группу

def classify_warehouse(g: pd.DataFrame, min_train_days: int = 42) -> WarehouseGroup:
    """
    Классификация одного склада по четырём группам.
    
    Критерии:
      D — холодный старт: слишком мало данных
      C — разреженный:    zero_ratio > 0.7  (70%+ нулей)
      B — прерывистый:    zero_ratio > 0.2 И CV² > 0.5  (Syntetos-критерий)
      A — регулярный:     остальные
    """
    name = g["warehouse"].iloc[0]
    oos_ratio  = float(g["is_oos"].mean())
    
    # Чистые дни (не OOS)
    clean = g[~g["is_oos"]]["orders"].astype(float)
    clean_days = len(clean)
    
    # D: не хватает данных
    if clean_days < min_train_days:
        return WarehouseGroup(
            name, "D", oos_ratio, float((clean == 0).mean()),
            0.0, clean_days,
            f"Мало данных: {clean_days} < {min_train_days} дней"
        )
    
    zero_ratio = float((clean == 0).mean())
    
    # C: разреженный (>70% нулей среди чистых дней)
    if zero_ratio > 0.70:
        return WarehouseGroup(
            name, "C", oos_ratio, zero_ratio, 0.0, clean_days,
            f"Разреженный: {zero_ratio:.0%} нулей"
        )
    
    nonzero = clean[clean > 0]
    cv2 = float((nonzero.std() / nonzero.mean()) ** 2) if len(nonzero) > 1 else 0.0
    
    # B: прерывистый (по критерию Syntetos–Boylan)
    if zero_ratio > 0.20 and cv2 > 0.49:
        return WarehouseGroup(
            name, "B", oos_ratio, zero_ratio, cv2, clean_days,
            f"Прерывистый: zero={zero_ratio:.0%}, CV²={cv2:.2f}"
        )
    
    # A: регулярный
    return WarehouseGroup(
        name, "A", oos_ratio, zero_ratio, cv2, clean_days,
        "Регулярный спрос"
    )