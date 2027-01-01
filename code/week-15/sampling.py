"""Temperatura: la misma distribución, más segura o más pareja."""

import numpy as np

from attention import softmax

WORDS = ["hospital", "colegio", "puerto", "río"]
SCORES = np.array([3.0, 2.0, 1.0, -1.0])


def with_temperature(scores: np.ndarray, T: float) -> np.ndarray:
    return softmax(scores / T)


if __name__ == "__main__":
    print(f"{'T':>5} " + "".join(f"{w:>10}" for w in WORDS))
    for T in (0.25, 0.5, 1.0, 2.0, 10.0):
        print(f"{T:5} " + "".join(f"{p:10.3f}" for p in with_temperature(SCORES, T)))
