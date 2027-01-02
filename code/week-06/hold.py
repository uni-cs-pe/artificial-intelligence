"""Plantarse o seguir: se suman los dados que salen, y un 1 borra lo acumulado."""

from fractions import Fraction
from functools import cache

CAP = 60  # desde aquí se obliga a plantarse: así la recursión termina


@cache
def value(points: int) -> Fraction:
    """Lo que se espera cobrar con `points` acumulados, decidiendo lo mejor en cada tirada."""
    return Fraction(points) if points >= CAP else max(Fraction(points), roll(points))


def roll(points: int) -> Fraction:
    """Lo que se espera cobrar si se tira una vez más y después se decide lo mejor."""
    return sum(value(points + face) for face in range(2, 7)) / 6


if __name__ == "__main__":
    print("acumulado   plantarse   tirar")
    for points in (0, 10, 18, 19, 20, 21, 25):
        print(f"{points:9} {points:11} {float(roll(points)):7.2f}")
    print("Se planta desde", next(p for p in range(CAP) if roll(p) <= p))
