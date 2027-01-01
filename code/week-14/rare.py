"""Una clase rara: 10000 llamadas simuladas, de las que el 2 % son emergencias graves."""

import numpy as np


def calls(n: int, rng: np.random.Generator, rate: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """La puntuación de un detector imperfecto (en [0, 1]) y si la llamada era grave."""
    y = (rng.random(n) < rate).astype(int)
    z = rng.normal(np.where(y == 1, 1.2, -2.2), 1.2)
    return 1 / (1 + np.exp(-z)), y


def confusion(alarm: np.ndarray, y: np.ndarray) -> tuple[int, int, int, int]:
    """(TP, FP, FN, TN)."""
    alarm = alarm.astype(bool)
    return (int((alarm & (y == 1)).sum()), int((alarm & (y == 0)).sum()),
            int((~alarm & (y == 1)).sum()), int((~alarm & (y == 0)).sum()))


def rates(tp: int, fp: int, fn: int, tn: int) -> tuple[float, float, float]:
    """(accuracy, precision, recall). Sin alarmas, la precision no está definida: nan."""
    return (tp + tn) / (tp + fp + fn + tn), tp / (tp + fp) if tp + fp else float("nan"), tp / (tp + fn)


def main() -> None:
    score, y = calls(10000, np.random.default_rng(14))
    print(f"{'umbral':>8} {'TP':>5} {'FP':>5} {'FN':>5} {'TN':>6} {'accuracy':>9} {'precision':>10} {'recall':>7}")
    for name, alarm in [("nunca", np.zeros(len(y)))] + [(t, score >= t) for t in (0.9, 0.5, 0.3, 0.1)]:
        m = confusion(alarm, y)
        a, p, r = rates(*m)
        print(f"{name:>8} {m[0]:5} {m[1]:5} {m[2]:5} {m[3]:6} {a:9.3f} {p:10.3f} {r:7.3f}")


if __name__ == "__main__":
    main()
