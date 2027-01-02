"""Tres agentes en la misma ciudad: uno reflejo, uno con metas y uno con utilidad.

El reflejo solo mira por dónde viene y qué calles ve abiertas: sigue de frente; si
no puede, dobla a la derecha; si no, a la izquierda, y en un callejón regresa.
"""

import math

from city_search import endpoints
from mundo import City, load_pisco, shake
from search import bfs, uniform_cost

SIZE = 4
START, HOSPITAL = (0, 0), (2, 2)  # (fila, columna); la fila 0 es la de arriba
SLOW = {((1, 2), (2, 2)), ((2, 1), (2, 2))}  # calles con escombros: 5 minutos y no 1
MOVES = {"este": (0, 1), "sur": (1, 0), "oeste": (0, -1), "norte": (-1, 0)}
TURN_RIGHT = {"este": "sur", "sur": "oeste", "oeste": "norte", "norte": "este"}
QUAKES = 30


def successors(corner):
    r, c = corner
    out = []
    for dr, dc in MOVES.values():
        other = (r + dr, c + dc)
        if 0 <= other[0] < SIZE and 0 <= other[1] < SIZE:
            slow = (corner, other) in SLOW or (other, corner) in SLOW
            out.append((other, 5 if slow else 1))
    return out


def reflex_grid(corner=START, heading="este"):
    """Devuelve el recorrido hasta llegar o hasta repetir (esquina, dirección)."""
    path, seen = [corner], set()
    while corner != HOSPITAL and (corner, heading) not in seen:
        seen.add((corner, heading))
        right = TURN_RIGHT[heading]
        back = TURN_RIGHT[right]
        for option in (heading, right, TURN_RIGHT[back], back):
            other = (corner[0] + MOVES[option][0], corner[1] + MOVES[option][1])
            if other in dict(successors(corner)):
                corner, heading = other, option
                break
        path.append(corner)
    return path


def turn(city: City, a: int, b: int, c: int) -> float:
    """Cuántos grados se dobla en b al venir de a e ir a c. Positivo, a la derecha."""
    (xa, ya), (xb, yb), (xc, yc) = (city.positions[i] for i in (a, b, c))
    angle = math.degrees(math.atan2(yb - ya, xb - xa) - math.atan2(yc - yb, xc - xb))
    return (angle + 180) % 360 - 180


def reflex_city(city: City, start: int, goal: int) -> tuple[bool, int]:
    """¿Llega? ¿Cuántos tramos recorrió hasta llegar o hasta empezar a repetir?"""
    before, here, seen = start, start, set()
    while here != goal and (before, here) not in seen:
        seen.add((before, here))
        exits = [b for b, _ in city.neighbors(here)]
        if not exits:
            return False, len(seen)

        def preference(b):
            if before == here:
                return (0, b)
            angle = turn(city, before, here, b)
            if abs(angle) <= 45:
                return (0, abs(angle))
            if b == before:
                return (3, 0)
            return (1, angle) if angle > 0 else (2, -angle)

        before, here = here, min(exits, key=preference)
    return here == goal, len(seen)


def main() -> None:
    walk = reflex_grid()
    print(f"Reflejo       {len(walk) - 1:2} tramos y vuelve a la misma situación. ¿Llegó? {HOSPITAL in walk}")
    for name, method in (("Con metas", bfs), ("Con utilidad", uniform_cost)):
        r = method(START, lambda s: s == HOSPITAL, successors)
        print(f"{name:13} {len(r.path) - 1:2} tramos, {r.cost:.0f} minutos")

    arrived, possible, steps = 0, 0, []
    for seed in range(QUAKES):
        city = shake(load_pisco(), seed)
        start, goal = endpoints(city)
        if bfs(start, lambda s: s == goal, city.neighbors).path is None:
            continue
        possible += 1
        ok, n = reflex_city(city, start, goal)
        arrived += ok
        steps.append(n)
    print(f"Pisco, sismos con ruta: {possible}. El reflejo llega en {arrived}; "
          f"en los demás repite antes de {max(steps) + 1} tramos")


if __name__ == "__main__":
    main()
