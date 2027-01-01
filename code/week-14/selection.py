"""Elegir mirando el conjunto de prueba: modelos que solo adivinan parecen buenos."""

import numpy as np


def best_guesser(models: int, examples: int, rng: np.random.Generator) -> tuple[float, float]:
    """Cada modelo responde al azar. Devuelve el accuracy del elegido donde se eligió y en datos nuevos."""
    y, new_y = rng.integers(2, size=examples), rng.integers(2, size=10000)
    guesses = rng.integers(2, size=(models, examples))
    scores = (guesses == y).mean(axis=1)
    return float(scores.max()), float((rng.integers(2, size=10000) == new_y).mean())


if __name__ == "__main__":
    print("Modelos que responden al azar, 50 ejemplos, promedio de 200 repeticiones")
    print(f"{'modelos':>8} {'donde se eligió':>16} {'datos nuevos':>13}")
    rng = np.random.default_rng(14)
    for models in (1, 10, 100, 1000):
        chosen, fresh = np.mean([best_guesser(models, 50, rng) for _ in range(200)], axis=0)
        print(f"{models:8} {chosen:16.3f} {fresh:13.3f}")
