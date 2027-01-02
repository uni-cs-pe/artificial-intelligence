"""La pérdida de no mirar nada: decir siempre la misma probabilidad."""

import numpy as np


def constant_loss(q: float, rate: float) -> float:
    """Log loss de decir siempre q cuando la fracción de positivos es `rate`."""
    return float(-(rate * np.log(q) + (1 - rate) * np.log(1 - q)))


if __name__ == "__main__":
    print("positivos  mejor pérdida sin mirar nada")
    for rate in (0.5, 0.2, 0.02):
        print(f"{rate:9} {constant_loss(rate, rate):10.3f}")
    print(f"Con 2 % de positivos, decir siempre 0.5 cuesta {constant_loss(0.5, 0.02):.3f}, y decir 0.001, {constant_loss(0.001, 0.02):.3f}")
