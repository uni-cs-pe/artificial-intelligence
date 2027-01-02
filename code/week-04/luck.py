"""Si dos métodos fueran iguales, cada semilla sería una moneda. ¿Qué tan raro es ganar k de 30?"""

from math import comb


def at_least(wins: int, n: int) -> float:
    """Probabilidad de sacar `wins` o más caras en n lanzamientos de una moneda justa."""
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2**n


if __name__ == "__main__":
    print("ganadas de 30   una moneda saca eso o más   uno de los dos lados lo logra")
    for wins in (16, 18, 20, 21, 22, 24):
        p = at_least(wins, 30)
        print(f"{wins:13} {p:27.3f} {2 * p:31.3f}")
