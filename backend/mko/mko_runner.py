# mko_runner.py

from __future__ import annotations
import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.optimize import minimize
from pymoo.termination import get_termination


def run_mko_raw(problem, pop_size: int = 100, n_gen: int = 200):
    """
    Запускает NSGA-II на задаче WarehouseProblemV3.
    Возвращает объект result pymoo.
    result.X  — матрица решений [n_solutions × n_var]
    result.F  — матрица значений [n_solutions × 3]
    Если feasible-решений нет — возвращает все решения (в т.ч. с нарушениями).
    """
    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=IntegerRandomSampling(),
        crossover=SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair()),
        mutation=PM(prob=1.0 / problem.n_var, eta=20, vtype=float, repair=RoundingRepair()),
        eliminate_duplicates=True,
    )
    termination = get_termination("n_gen", n_gen)
    result = minimize(
        problem,
        algorithm,
        termination,
        seed=42,
        verbose=False,
    )

    if result.X is None or len(result.X) == 0:
        pop = result.algorithm.pop
        result.X = np.array([ind.X for ind in pop])
        result.F = np.array([ind.F for ind in pop])

    return result


class RoundingRepair:
    """Округляет вещественные гены до целых после кроссовера/мутации."""
    def do(self, problem, pop, **kwargs):
        for ind in pop:
            ind.X = np.clip(np.round(ind.X).astype(int), problem.xl, problem.xu)
        return pop