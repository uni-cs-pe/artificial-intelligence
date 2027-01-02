"""Qué hace Gibbs con dos variables: repartir entre dos mundos, una variable por vez.

No sortea nada. Lleva la cuenta exacta de qué tan probable es estar en cada mundo.
"""

import numpy as np

# Filas: x = sí, no. Columnas: y = sí, no.
LOOSE = np.array([[0.4, 0.2], [0.1, 0.3]])
TIED = np.array([[0.495, 0.005], [0.005, 0.495]])
STUCK = np.array([[0.5, 0.0], [0.0, 0.5]])
START = np.array([[0.0, 0.0], [0.0, 1.0]])        # se empieza en (no, no)


def share(mass: np.ndarray, p: np.ndarray, axis: int) -> np.ndarray:
    """Junta los dos mundos que solo difieren en la variable `axis` y los reparte en la proporción de p."""
    return mass.sum(axis=axis, keepdims=True) * p / p.sum(axis=axis, keepdims=True)


def passes(p: np.ndarray, n: int) -> list[np.ndarray]:
    """La distribución al comienzo y después de cada una de n pasadas: primero x, después y."""
    out = [START]
    for _ in range(n):
        out.append(share(share(out[-1], p, 0), p, 1))
    return out


def main() -> None:
    print("sueltas         si,si   si,no   no,si   no,no")
    mass = START
    print("comienzo     ", "  ".join(f"{v:.4f}" for v in mass.ravel()))
    for k in range(1, 4):
        for axis, name in enumerate("xy"):
            mass = share(mass, LOOSE, axis)
            print(f"{k}, sortea {name}  ", "  ".join(f"{v:.4f}" for v in mass.ravel()))
    print("la red       ", "  ".join(f"{v:.4f}" for v in LOOSE.ravel()))
    print("\nP(x = si) según las pasadas")
    print("pasadas  sueltas   atadas   con ceros")
    runs = [passes(p, 200) for p in (LOOSE, TIED, STUCK)]
    for k in (0, 1, 2, 5, 20, 50, 100, 200):
        print(f"{k:7} " + " ".join(f"{r[k][0].sum():8.4f}" for r in runs))
    stay = TIED[0, 0] / TIED[0].sum()
    change = 2 * stay * (1 - stay)
    print(f"Atadas: x cambia en {100 * change:.2f} % de las pasadas, una vez cada {1 / change:.1f}")


if __name__ == "__main__":
    main()
