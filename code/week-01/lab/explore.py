"""Comparar en Pisco. Corre cuando rescue.py está completo."""

from mundo import load_pisco, shake
from rescue import PriorityQueue, Queue, Stack, medicine_problem, search

city = shake(load_pisco(), seed=56)
start = city.places_of("bomberos")[0].node
goal = next(p.node for p in city.places if p.name == "Hospital de Pisco")
depots = [p.node for p in city.places_of("centro de salud")]

print("De los bomberos al hospital")
for frontier in (Queue(), Stack(), PriorityQueue()):
    path, cost, expanded = search(start, lambda s: s == goal, city.neighbors, frontier)
    print(f"  {type(frontier).__name__:14} {cost / 60:6.1f} min {len(path) - 1:4} tramos {len(expanded):5} expandidas")

print("Pasando antes por un centro de salud")
path, cost, expanded = search(*medicine_problem(city, start, depots, goal), PriorityQueue())
print(f"  {'PriorityQueue':14} {cost / 60:6.1f} min {len(path) - 1:4} tramos {len(expanded):5} expandidas")
corners = [corner for corner, _ in path]
print("  Esquinas repetidas en la ruta:", len(corners) - len(set(corners)))

# Para pensar: ¿cuántos estados tiene como máximo el segundo problema? ¿Por qué una
# ruta óptima puede pasar dos veces por la misma esquina sin repetir ningún estado?
