"""Horarios de examen al azar: 24 cursos, 4 turnos, y choques entre cursos con alumnos en común."""

import statistics

import numpy as np

from csp import CSP, backtrack, coloring
from peru import METHODS

COURSES, SLOTS, PROBLEMS, LIMIT = 24, 4, 40, 100_000


def exams(seed: int, clash: float, courses: int = COURSES, slots: int = SLOTS) -> CSP:
    """Dos cursos chocan con probabilidad `clash`: no pueden ir en el mismo turno."""
    rng = np.random.default_rng(seed)
    pairs = [(a, b) for a in range(courses) for b in range(a + 1, courses) if rng.random() < clash]
    return coloring(range(courses), pairs, range(1, slots + 1))


def main() -> None:
    print(f"{COURSES} cursos, {SLOTS} turnos, {PROBLEMS} horarios por fila. Tope: {LIMIT} asignaciones")
    print(f"{'choque':>6} {'con solución':>13}" + "".join(f"{name.strip():>18}" for name in METHODS))
    for clash in (0.2, 0.3, 0.4, 0.5, 0.6):
        runs = {name: [backtrack(exams(seed, clash), limit=LIMIT, **options) for seed in range(PROBLEMS)]
                for name, options in METHODS.items()}
        solvable = sum(out.solution is not None for out in runs["  con MRV"])
        medians = [statistics.median(out.assignments for out in r) for r in runs.values()]
        print(f"{clash:6.1f} {solvable:13}" + "".join(f"{m:18.0f}" for m in medians))
        gave_up = [sum(not out.finished for out in r) for r in runs.values()]
        if any(gave_up):
            print(f"{'':6} {'se rinden':>13}" + "".join(f"{g:18}" for g in gave_up))


if __name__ == "__main__":
    main()
