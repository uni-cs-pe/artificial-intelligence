"""Un sensor que se traba: sus errores vienen juntos. Hora por hora tiene las mismas tablas que el de siempre."""

import numpy as np

from hmm import HMM, filter_beliefs, simulate
from pump import LOW, PUMP

STUCK = 0.05                                       # fracción del tiempo que pasa trabado en «baja»
RELEASE = 0.10                                     # P(destrabarse en una hora): dura 10 horas en promedio
JAM = RELEASE * STUCK / (1 - STUCK)                # P(trabarse): deja esa fracción como estacionaria
HOURS, SEED = 60_000, 0


def full_model() -> HMM:
    """Cuatro estados: (bomba, sensor). Sano, se equivoca lo justo para que el promedio sea la tabla de PUMP."""
    sensor = np.array([[1 - JAM, JAM], [RELEASE, 1 - RELEASE]])
    healthy = (PUMP.sense[:, LOW] - STUCK) / (1 - STUCK)
    low = np.array([healthy[0], 1, healthy[1], 1])
    return HMM(("bien, sano", "bien, trabado", "falla, sano", "falla, trabado"), PUMP.signals,
               np.kron(PUMP.start, [1 - STUCK, STUCK]), np.kron(PUMP.move, sensor), np.column_stack([1 - low, low]))


def run(hours: int = HOURS, seed: int = SEED) -> dict:
    """La verdad y P(falla) según los dos modelos, con señales del sensor que se traba y del de siempre."""
    full = full_model()
    states, seen = simulate(full, hours, np.random.default_rng(seed))
    truth = np.array(states) >= 2
    other, usual = simulate(PUMP, hours, np.random.default_rng(seed))
    return {
        "errores sueltos, modelo de 2 estados": (np.array(other) == 1, filter_beliefs(PUMP, usual)[0][:, 1]),
        "sensor que se traba, modelo de 2 estados": (truth, filter_beliefs(PUMP, seen)[0][:, 1]),
        "sensor que se traba, modelo de 4 estados": (truth, filter_beliefs(full, seen)[0][:, 2:].sum(axis=1)),
    }


def sure(truth: np.ndarray, p: np.ndarray, level: float = 0.9) -> tuple[int, float, float]:
    """(horas en que dijo más de `level`, el promedio de lo que dijo, la fracción en que había falla)."""
    at = p > level
    return int(at.sum()), float(p[at].mean()), float(truth[at].mean())


def main() -> None:
    low = full_model().sense[:, LOW]
    print("P(baja) con el sensor sano:  bien {:.4f}  falla {:.4f};  trabado: 1".format(low[0], low[2]))
    print(f"\n{HOURS:,} horas. Cuando el filtro dice más de 0.9:       horas   dice   era falla")
    for name, (truth, p) in run().items():
        n, said, real = sure(truth, p)
        print(f"{name:47} {n:9,} {said:7.3f} {real:9.3f}")
    print("\nSolo lecturas bajas. P(falla):")
    print("lecturas            1      2      3      5     10     20     40")
    full = full_model()
    for name, p in (("2 estados", filter_beliefs(PUMP, [LOW] * 40)[0][:, 1]), ("4 estados", filter_beliefs(full, [LOW] * 40)[0][:, 2:].sum(axis=1))):
        print(f"{name:12} ", " ".join(f"{p[t - 1]:6.3f}" for t in (1, 2, 3, 5, 10, 20, 40)))


if __name__ == "__main__":
    main()
