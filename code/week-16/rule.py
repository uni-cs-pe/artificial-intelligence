"""Lo que había antes del modelo: visitar a quienes tienen más visitas registradas."""

import numpy as np

from label import CAPACITY, features, fit_line, people, predict, top
from rates import by_group, show


def measured_people(seed: int = 16, n: int = 20000) -> dict[str, np.ndarray]:
    """Las mismas personas con las que mide `label.experiment`."""
    rng = np.random.default_rng(seed)
    people(n, rng)  # las de entrenamiento, que aquí no se usan
    return people(n, rng)


def by_visits(d: dict[str, np.ndarray], rng: np.random.Generator) -> np.ndarray:
    """Las personas con más visitas; los empates, por sorteo."""
    return top(d["visits"] + rng.random(len(d["visits"])))


def main() -> None:
    d = measured_people()
    far = d["zona"] == "lejos"
    serious = d["need"] >= np.quantile(d["need"], 1 - CAPACITY)
    print("La regla anterior: más visitas registradas")
    show(by_group(by_visits(d, np.random.default_rng(0)), serious, d["zona"]))
    six = d["visits"] == 6
    print(f"Con 6 visitas, la necesidad promedio es {d['need'][six & ~far].mean():.2f} cerca y {d['need'][six & far].mean():.2f} lejos")
    X = features(d, False)
    guess = predict(fit_line(X, far.astype(float)), X) > 0.5
    print(f"Adivinar la zona con las visitas y el examen: {np.mean(guess == far):.3f}; decir siempre cerca: {np.mean(~far):.3f}")


if __name__ == "__main__":
    main()
