"""De dónde sale la puntuación de una persona, y qué tendría que cambiar para que entrara."""

import numpy as np

from label import CAPACITY, MODELS, features, fit_line, people, predict

PEOPLE = {"Rosa, cerca": (9.0, 3.0), "Julio, lejos": (5.0, 3.0)}  # visitas y examen


def trained(name: str = "predice gasto", seed: int = 16, n: int = 20000) -> tuple[np.ndarray, float]:
    """Los pesos del modelo (base, visitas, examen) y la puntuación del último que entra."""
    rng = np.random.default_rng(seed)
    train, test = people(n, rng), people(n, rng)
    target, zone = MODELS[name]
    w = fit_line(features(train, zone), train[target])
    return w, float(np.sort(predict(w, features(test, zone)))[-round(CAPACITY * n)])


def parts(w: np.ndarray, visits: float, exam: float) -> tuple[float, float, float]:
    return float(w[0]), float(w[1] * visits), float(w[2] * exam)


def main() -> None:
    w, cut = trained()
    print(f"puntuación = {w[0]:.1f} + {w[1]:.1f} * visitas + {w[2]:.1f} * examen; entra quien llega a {cut:.1f}")
    for name, (visits, exam) in PEOPLE.items():
        base, v, e = parts(w, visits, exam)
        total = base + v + e
        print(f"{name:13} base {base:.1f}  visitas {v:6.1f}  examen {e:6.1f}  total {total:6.1f}  {'entra' if total >= cut else 'queda fuera'}")
        if total < cut:
            print(f"{'':13} le faltan {cut - total:.1f}: entraría con {int(np.ceil((cut - total) / w[1]))} visitas más")


if __name__ == "__main__":
    main()
