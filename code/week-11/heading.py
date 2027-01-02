"""Una persona que camina de ida y vuelta: su posición sola no basta para predecir el paso que sigue."""

import numpy as np

CELLS = 10                 # un pasillo que da la vuelta
KEEP = 0.9                 # P(seguir en el mismo sentido)
STEPS = 100_000
SEED = 0


def walk(steps: int = STEPS, seed: int = SEED) -> np.ndarray:
    """Las posiciones de una caminata: en cada paso sigue en su sentido con KEEP y, si no, se da la vuelta."""
    rng = np.random.default_rng(seed)
    turns = np.where(rng.random(steps) < KEEP, 1, -1)
    return np.cumsum(np.cumprod(turns)) % CELLS


def right_after(cells: np.ndarray, here: int, before: int | None = None) -> float:
    """Entre las veces que estuvo en `here` (viniendo de `before`), la fracción en que pasó a la celda siguiente."""
    at = cells[1:-1] == here
    if before is not None:
        at &= cells[:-2] == before
    return float((cells[2:][at] == (here + 1) % CELLS).mean())


def main() -> None:
    cells = walk()
    print("Está en la celda 5. ¿Con qué frecuencia pasa a la 6?")
    print(f"  sin saber nada más:   {right_after(cells, 5):.3f}")
    print(f"  si venía de la 4:     {right_after(cells, 5, 4):.3f}")
    print(f"  si venía de la 6:     {right_after(cells, 5, 6):.3f}")


if __name__ == "__main__":
    main()
