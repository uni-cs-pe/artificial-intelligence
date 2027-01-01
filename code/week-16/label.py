"""Una etiqueta mal elegida: predecir gasto en lugar de necesidad.

Todo es simulado. Un programa de visitas a domicilio tiene cupo para el 20 % de
las personas. Las dos zonas tienen la misma necesidad, pero quien vive lejos del
centro de salud va menos veces y, con la misma enfermedad, gasta menos.
"""

import numpy as np

from rates import by_group, show

CAPACITY = 0.2


def people(n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    far = rng.random(n) < 0.4
    need = rng.gamma(2.0, 1.0, n)                                 # lo que importa
    access = np.where(far, 0.6, 1.0)
    visits = rng.poisson(3 * need * access)                       # lo que se registra
    return {
        "zona": np.where(far, "lejos", "cerca"), "need": need, "visits": visits.astype(float),
        "exam": need + rng.normal(0, 0.7, n),                     # un examen, igual para todos
        "spend": 100 * need * access * rng.lognormal(0, 0.3, n),  # el gasto del año siguiente
    }


def fit_line(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mínimos cuadrados con término independiente."""
    return np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]), y, rcond=None)[0]


def predict(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(X)), X]) @ w


def top(score: np.ndarray, capacity: float = CAPACITY) -> np.ndarray:
    chosen = np.zeros(len(score), dtype=bool)
    chosen[np.argsort(-score)[:round(capacity * len(score))]] = True
    return chosen


def features(d: dict[str, np.ndarray], use_zone: bool) -> np.ndarray:
    columns = [d["visits"], d["exam"]]
    if use_zone:  # una recta distinta para cada zona
        far = (d["zona"] == "lejos").astype(float)
        columns += [far, far * d["visits"], far * d["exam"]]
    return np.column_stack(columns)


MODELS = {"predice gasto": ("spend", False), "predice necesidad": ("need", False), "predice necesidad y usa la zona": ("need", True)}


def experiment(seed: int = 16, n: int = 20000) -> dict[str, dict]:
    """Entrena con unas personas y mide en otras, con el mismo cupo para cada modelo."""
    rng = np.random.default_rng(seed)
    train, test = people(n, rng), people(n, rng)
    serious = test["need"] >= np.quantile(test["need"], 1 - CAPACITY)
    return {name: by_group(top(predict(fit_line(features(train, zone), train[target]), features(test, zone))), serious, test["zona"])
            for name, (target, zone) in MODELS.items()}


def main() -> None:
    for name, table in experiment().items():
        print(f"El modelo {name}")
        show(table)


if __name__ == "__main__":
    main()
