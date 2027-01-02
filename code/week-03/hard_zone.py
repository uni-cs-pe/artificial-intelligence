"""Dónde está lo difícil: horarios al azar con MRV, probabilidad por probabilidad."""

import statistics
from math import comb, factorial

from compare import COURSES, SLOTS, exams
from csp import backtrack

CLASHES = [0.10, 0.15, 0.20, 0.25, 0.30, 0.325, 0.35, 0.375, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70]
PROBLEMS = 100


def expected(clash: float, courses: int = COURSES, slots: int = SLOTS) -> float:
    """Cuántas soluciones tiene, en promedio, un horario al azar.

    Un reparto con s_1, ..., s_k cursos por turno sirve si no choca ninguno de los pares que comparten turno.
    """
    def parts(left, k):
        if k == 1:
            yield (left,)
            return
        for s in range(left + 1):
            for rest in parts(left - s, k - 1):
                yield (s, *rest)

    total = 0.0
    for split in parts(courses, slots):
        ways = factorial(courses)
        for s in split:
            ways //= factorial(s)
        total += ways * (1 - clash) ** sum(comb(s, 2) for s in split)
    return total


def measure(problems: int = PROBLEMS) -> list[dict]:
    rows = []
    for clash in CLASHES:
        runs = [backtrack(exams(seed, clash), forward=True, mrv=True) for seed in range(problems)]
        work = sorted(out.assignments for out in runs)
        rows.append({"clash": clash, "solved": sum(out.solution is not None for out in runs) / problems,
                     "median": statistics.median(work), "p90": work[int(0.9 * problems)], "worst": work[-1],
                     "expected": expected(clash)})
    return rows


if __name__ == "__main__":
    print(f"{PROBLEMS} horarios por fila, con forward checking y MRV")
    print("choque  con solución  mediana  nueve de diez  peor  soluciones esperadas")
    for r in measure():
        print(f"{r['clash']:6.3f} {r['solved']:12.0%} {r['median']:8.0f} {r['p90']:14} {r['worst']:5} {r['expected']:22.2g}")
