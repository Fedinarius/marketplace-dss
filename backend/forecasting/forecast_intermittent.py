import numpy as np
import pandas as pd

# ── Группа B: метод Кростона ──────────────────────
def fit_croston(ts: pd.Series, horizon: int, alpha: float = 0.1) -> np.ndarray:
    """
    метод Кростона для прерывистого спроса.
    Отдельно сглаживает: размер ненулевого спроса и интервал между ними.
    """
    vals = ts.values.astype(float)
    
    nz_idx = np.where(vals > 0)[0]
    if len(nz_idx) == 0:
        return np.zeros(horizon)
    
    z = vals[nz_idx[0]]          
    p = nz_idx[0] + 1.0      
    
    for i in range(1, len(vals)):
        if vals[i] > 0:
            z = alpha * vals[i] + (1 - alpha) * z
            prev = max(j for j in range(i) if vals[j] > 0) if any(vals[:i] > 0) else i
            actual_p = i - prev
            p = alpha * actual_p + (1 - alpha) * p
    
    rate = z / max(p, 1e-9)    
    return np.full(horizon, max(0.0, rate))


# ── Группа B: TSB ─────────────────
def fit_tsb(ts: pd.Series, horizon: int,
            alpha: float = 0.1, beta: float = 0.1) -> np.ndarray:
    """
    TSB — улучшенный Кростон, не устаревает (Croston устаревает при отсутствии спроса).
    """
    vals = ts.values.astype(float)
    
    # Инициализация
    p_t = float(np.mean(vals > 0)) or 0.1
    nz  = vals[vals > 0]
    d_t = float(nz.mean()) if len(nz) > 0 else 1.0
    
    for v in vals:
        if v > 0:
            p_t = (1 - beta) * p_t + beta * 1.0
            d_t = (1 - alpha) * d_t + alpha * v
        else:
            p_t = (1 - beta) * p_t   
    
    rate = p_t * d_t
    return np.full(horizon, max(0.0, rate))


# ── Группа C: Bootstrap-агрегация ────────────────────────────────
def fit_bootstrap(ts: pd.Series, horizon: int,
                  n_boot: int = 500, seed: int = 42) -> np.ndarray:
    """
    Для разреженного спроса: Bootstrap resample из ненулевых наблюдений.
    Возвращает ожидаемое значение (для оптимизации) и квантиль 0.9 (для страхового запаса).
    """
    rng  = np.random.default_rng(seed)
    vals = ts.values.astype(float)
    nz   = vals[vals > 0]
    
    if len(nz) == 0:
        return np.zeros(horizon)
    
    p_demand = float(np.mean(vals > 0)) 
    
    boot_means = []
    for _ in range(n_boot):
        sample = rng.choice(nz, size=horizon, replace=True)
        occurs = rng.binomial(1, p_demand, size=horizon)
        boot_means.append(float((sample * occurs).mean()))
    
    return np.full(horizon, float(np.mean(boot_means)))


# ── Группа D: аналоговый прогноз ────────────────────────────────
def fit_analog(
    ts_new: pd.Series,
    all_series: dict[str, pd.Series],   # {склад: ряд} других складов
    horizon: int,
    top_k: int = 3
) -> np.ndarray:
    """
    Холодный старт: находим k наиболее похожих складов по профилю
    первых N дней и усредняем их дальнейшую траекторию.
    """
    n = len(ts_new)
    candidates = {}
    
    for wh_name, ts_ref in all_series.items():
        if len(ts_ref) <= n:
            continue
        ref_start = ts_ref.iloc[:n]
        scale = ref_start.mean() or 1.0
        diff  = (ts_new.values / scale - ref_start.values / scale)
        candidates[wh_name] = float(np.sqrt(np.mean(diff ** 2)))
    
    if not candidates:
        return np.full(horizon, float(ts_new.mean()))
    
    best = sorted(candidates, key=candidates.get)[:top_k]
    forecasts = []
    for wh_name in best:
        ts_ref = all_series[wh_name]
        future = ts_ref.iloc[n:n + horizon].values
        if len(future) == horizon:
            forecasts.append(future)
    
    if not forecasts:
        return np.full(horizon, float(ts_new.mean()))
    
    return np.mean(forecasts, axis=0)   