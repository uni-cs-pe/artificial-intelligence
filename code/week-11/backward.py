"""Los números del suavizado: lo que dice el pasado, lo que dice el futuro y su producto."""

import numpy as np

from hmm import HMM, filter_beliefs, simulate, smooth
from pump import PUMP, SEEN

LONG, SEED = 48, 3


def futures(hmm: HMM, seen) -> np.ndarray:
    """b_t(i) = P(señales después de t | estado i en t), sin reescalar: solo para pocos pasos."""
    rows = [np.ones(len(hmm.start))]
    for e in reversed(seen[1:]):
        rows.append(hmm.move @ (hmm.sense[:, e] * rows[-1]))
    return np.array(rows[::-1])


def long_run(seed: int = SEED) -> tuple[list[int], list[int], np.ndarray, np.ndarray]:
    """(estados, señales, P(falla) filtrada, P(falla) suavizada) de una corrida de LONG horas."""
    states, seen = simulate(PUMP, LONG, np.random.default_rng(seed))
    return states, seen, filter_beliefs(PUMP, seen)[0][:, 1], smooth(PUMP, seen)[:, 1]


def mistakes(seed: int) -> tuple[int, int]:
    """En cuántas horas de la corrida el estado más probable no era el verdadero: filtrado y suavizado."""
    states, _, now, after = long_run(seed)
    return tuple(int(((p > 0.5) != np.array(states)).sum()) for p in (now, after))


def main() -> None:
    past, later = filter_beliefs(PUMP, SEEN)[0], futures(PUMP, SEEN)
    print("hora  lectura  f(bien) f(falla)  b(bien) b(falla)  f·b(bien) f·b(falla)  suavizado")
    for t, (f, b) in enumerate(zip(past, later)):
        both = f * b
        print(f"{t + 1:4} {PUMP.signals[SEEN[t]]:>8} {f[0]:8.4f} {f[1]:8.4f} {b[0]:8.4f} {b[1]:8.4f} {both[0]:10.4f} {both[1]:10.4f} {both[1] / both.sum():10.4f}")
    now, after = mistakes(SEED)
    print(f"\n{LONG} horas: el filtrado se equivoca en {now} y el suavizado en {after}")
    many = np.array([mistakes(s) for s in range(300)])
    print(f"Promedio de 300 corridas: {many[:, 0].mean():.1f} y {many[:, 1].mean():.1f}. "
          f"El suavizado se equivoca más en {(many[:, 1] > many[:, 0]).sum()}")


if __name__ == "__main__":
    main()
