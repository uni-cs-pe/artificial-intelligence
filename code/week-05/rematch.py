"""El torneo de depth.py, contado por apertura y con una evaluación que no sabe nada."""

from connect4 import ConnectFour, center
from decisions import nothing
from depth import fixed, game, opening
from games import Count, search

LEFT_TO_RIGHT = ConnectFour()


def by_opening(a, b, openings) -> tuple[int, int, int]:
    """Aperturas donde `a` sacó más que `b` entre las dos partidas, donde quedaron iguales y donde sacó menos."""
    totals = [game(a, b, state) - game(b, a, state) for state in openings]
    return sum(t > 0 for t in totals), totals.count(0), sum(t < 0 for t in totals)


def from_the_edge(depth: int):
    """Sin evaluación y probando las columnas de la 0 a la 6: tampoco prefiere el centro al empatar."""
    return lambda state: search(LEFT_TO_RIGHT, state, depth, nothing, Count())[1]


if __name__ == "__main__":
    openings = [opening(seed) for seed in range(20)]
    print("20 aperturas, dos partidas en cada una. Aperturas a favor, iguales y en contra")
    print("profundidades    los dos con el centro   los dos sin evaluación")
    for deep, shallow in ((2, 1), (4, 2), (5, 4)):
        rows = [by_opening(fixed(deep, e), fixed(shallow, e), openings) for e in (center, nothing)]
        print(f"{deep} contra {shallow}      " + "".join(f"{w:10}{d:5}{l:5}   " for w, d, l in rows))
    w, d, l = by_opening(from_the_edge(2), from_the_edge(1), openings)
    print(f"2 contra 1, sin evaluación y probando de la columna 0 a la 6: {w} a favor, {d} iguales, {l} en contra")
    w, d, l = by_opening(fixed(4, center), fixed(4, nothing), openings)
    print(f"Centro contra nada, los dos a profundidad 4: {w} a favor, {d} iguales, {l} en contra")
