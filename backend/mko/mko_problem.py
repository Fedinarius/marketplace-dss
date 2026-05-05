# mko_problem.py
import numpy as np
from pymoo.core.problem import Problem


class WarehouseProblemV3(Problem):
    """
    МКО задача размещения товаров по складам маркетплейса.

    Переменные решения: x_ij — кол-во единиц товара j на складе i

    Целевые функции:
      f1 = Σ_i Σ_j [ c_ij*(p*x_ij - Σ_{k=1}^{p} q_ij^k*(p-k))
                    + d_ij*min(q_ij, x_ij) ]   — логистические затраты
      f2 = Σ_i Σ_j max(0, q_ij - x_ij)         — дефицит
      f3 = -Q_loc(x) / Q_real(x)                — локальность (минимизируем −f3)

    где:
      Q_loc(x)  = Σ_j Σ_k min(q_jk, Σ_{i∈R(k)} x_ij)
      Q_real(x) = Σ_i Σ_j min(x_ij, q_ij)
      R(k)      = {i | region_id[i] == k}

    Ограничения:
      G1: Σ_j x_ij ≤ W_i          — вместимость склада i
      G2: Σ_i x_ij ≤ P_j          — запас продавца по SKU j
      G3: Σ_j x_ij ≥ alpha*Σ_j q_ij — мин. покрытие склада i
    """

    def __init__(
        self,
        C: np.ndarray,        # [n_wh × n_sku] стоимость хранения
        D: np.ndarray,        # [n_wh × n_sku] стоимость доставки
        Q: np.ndarray,        # [n_wh × n_sku] прогнозный спрос
        W: np.ndarray,        # [n_wh]          вместимость
        P_vec: np.ndarray,    # [n_sku]          запас продавца
        region_ids: np.ndarray,  # [n_wh]        region_id каждого склада  ← новое
        horizon: int = 28,    # горизонт планирования p
        alpha: float = 0.20,
    ):
        self.n_wh  = C.shape[0]
        self.n_sku = C.shape[1]
        self.C, self.D, self.Q, self.W = C, D, Q, W
        self.P_vec      = np.asarray(P_vec, dtype=float)
        self.region_ids = np.asarray(region_ids, dtype=int)
        self.horizon    = horizon
        self.alpha      = alpha
        self.min_cover  = alpha * Q.sum(axis=1)

        # Уникальные регионы и маска принадлежности R(k)
        self.unique_regions = np.unique(self.region_ids)
        # region_mask[r_idx, i] = True если склад i принадлежит региону r_idx
        self.region_mask = np.array([
            self.region_ids == r for r in self.unique_regions
        ])  # shape: [n_regions, n_wh]

        # Верхние границы переменных
        xu = np.array([
            min(float(W[i]), float(self.P_vec[j]))
            for i in range(self.n_wh)
            for j in range(self.n_sku)
        ])

        super().__init__(
            n_var=self.n_wh * self.n_sku,
            n_obj=3,
            n_ieq_constr=self.n_wh + self.n_sku + self.n_wh,
            xl=np.zeros(self.n_wh * self.n_sku),
            xu=xu,
            vtype=int,
        )

    def _evaluate(self, X_pop, out, *args, **kwargs):
        pop_size = X_pop.shape[0]
        n_c = self.n_wh + self.n_sku + self.n_wh
        F = np.zeros((pop_size, 3))
        G = np.zeros((pop_size, n_c))

        p = self.horizon

        for idx, x_flat in enumerate(X_pop):
            x        = x_flat.reshape(self.n_wh, self.n_sku).astype(float)
            row_sums = x.sum(axis=1)   # [n_wh]
            col_sums = x.sum(axis=0)   # [n_sku]

            # ── f1: логистические затраты ──────────────────────────
            # Хранение: c_ij * (p*x_ij - Σ_{k=1}^{p} q_ij*(p-k))
            # Упрощение: Σ_{k=1}^{p}(p-k) = p*(p-1)/2,
            # при постоянном дневном спросе q_ij^k = q_ij/p:
            # c_ij*(p*x_ij - q_ij * p*(p-1)/2 / p)
            # = c_ij*(p*x_ij - q_ij*(p-1)/2)
            # Обнуляем отрицательный остаток (нельзя хранить меньше 0)
            storage = self.C * np.maximum(
                0.0,
                p * x - self.Q * (p - 1) / 2.0
            )
            delivery = self.D * np.minimum(self.Q, x)
            f1 = float(np.sum(storage + delivery))

            # ── f2: дефицит ────────────────────────────────────────
            f2 = float(np.sum(np.maximum(0.0, self.Q - x)))

            # ── f3: локальность ────────────────────────────────────
            # Q_real = Σ_i Σ_j min(x_ij, q_ij)
            q_real = float(np.sum(np.minimum(x, self.Q)))
            if q_real < 1e-9:
                f3 = 0.0
            else:
                # Q_loc = Σ_j Σ_k min(q_jk, Σ_{i∈R(k)} x_ij)
                q_loc = 0.0
                for r_mask in self.region_mask:
                    # Σ_{i∈R(k)} x_ij  → shape [n_sku]
                    x_region = x[r_mask].sum(axis=0)
                    # q_jk = Σ_{i∈R(k)} q_ij → прогнозный спрос в регионе
                    q_region = self.Q[r_mask].sum(axis=0)
                    q_loc   += float(np.sum(np.minimum(q_region, x_region)))
                f3 = -(q_loc / q_real)   # минимизируем отрицательное

            F[idx] = [f1, f2, f3]

            # ── Ограничения ────────────────────────────────────────
            G[idx, :self.n_wh]                        = row_sums - self.W
            G[idx, self.n_wh:self.n_wh + self.n_sku]  = col_sums - self.P_vec
            G[idx, self.n_wh + self.n_sku:]            = self.min_cover - row_sums

        out["F"] = F
        out["G"] = G