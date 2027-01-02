"""Una lista sin nombres: cuántas personas quedan solas en su combinación de datos.

La población es inventada: 20000 personas repartidas al azar en 200 manzanas,
con edades de 0 a 84 años.
"""

import numpy as np


def population(n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    block = rng.integers(200, size=n)
    age = rng.integers(85, size=n)
    return {"sexo": rng.integers(2, size=n), "edad": age, "manzana": block, "década": age // 10, "barrio": block // 20}


def group_sizes(d: dict[str, np.ndarray], columns: tuple[str, ...]) -> np.ndarray:
    """Para cada persona, cuántas comparten todos sus valores en esas columnas, ella incluida."""
    _, where, counts = np.unique(np.column_stack([d[c] for c in columns]), axis=0, return_inverse=True, return_counts=True)
    return counts[where.ravel()]


LISTS = (("sexo", "edad"), ("sexo", "manzana"), ("sexo", "edad", "manzana"), ("sexo", "década", "manzana"), ("sexo", "década", "barrio"))


def main() -> None:
    d = population(20000, np.random.default_rng(16))
    print(f"{'columnas de la lista':28} {'solas':>7} {'en grupos de menos de 5':>25} {'el grupo más chico':>20}")
    for columns in LISTS:
        size = group_sizes(d, columns)
        print(f"{', '.join(columns):28} {np.mean(size == 1):7.1%} {np.mean(size < 5):25.1%} {size.min():20}")


if __name__ == "__main__":
    main()
