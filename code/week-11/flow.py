"""Cien bombas que se malogran y se reparan: las cantidades se quedan quietas aunque las bombas no."""

import numpy as np

from pump import PUMP


def hours(start, steps: int, move=PUMP.move) -> list[np.ndarray]:
    """Cuántas bombas hay en cada estado al comienzo y después de cada hora, en promedio."""
    rows = [np.array(start, dtype=float)]
    for _ in range(steps):
        rows.append(rows[-1] @ move)
    return rows


def main() -> None:
    print("Cien bombas: buenas, malogradas, se malogran y se reparan en la hora que sigue")
    for t, (good, bad) in enumerate(hours([100, 0], 20), 1):
        if t <= 5 or t in (10, 20):
            print(f"{t:4} {good:7.2f} {bad:7.2f} {good * PUMP.move[0, 1]:7.2f} {bad * PUMP.move[1, 0]:7.2f}")
    print("\nDistancia de P(falla) a 1/3")
    a, b = (np.array(hours(s, 6))[:, 1] - 1 / 3 for s in ([1, 0], [0, 1]))
    print("si empieza bien    ", " ".join(f"{x:7.4f}" for x in a))
    print("si empieza en falla", " ".join(f"{x:7.4f}" for x in b))
    print("cada una entre la anterior:", " ".join(f"{y / x:.2f}" for x, y in zip(a, a[1:])))


if __name__ == "__main__":
    main()
