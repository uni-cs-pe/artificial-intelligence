"""Reinas grandes y un recorrido por 50 colegios de Pisco. Corre cuando visits.py está completo.

Una persona visita los 50 a pie, en línea recta entre uno y otro, y vuelve al primero.
"""

import statistics
import time
from pathlib import Path

import numpy as np

from mundo import load_pisco
from mundo.draw import draw_city
from visits import anneal_tour, descend_tours, min_conflicts, tour_length

STEPS, SEEDS = 20_000, 20

print("N reinas con mínimos conflictos, 10 semillas")
for n in (8, 50, 200):
    start = time.perf_counter()
    runs = [min_conflicts(n, seed) for seed in range(10)]
    solved = [steps for rows, steps in runs if rows]
    print(f"  n = {n:3}: resueltos {len(solved)} de 10, mediana de pasos {statistics.median(solved):5.0f}, {time.perf_counter() - start:.1f} s en esta máquina")

city = load_pisco()
nodes = list(dict.fromkeys(p.node for p in city.places_of("colegio")))[:50]
p = np.array([city.positions[n] for n in nodes])
dist = np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1])
print(f"Recorrido por {len(nodes)} colegios, {STEPS} inversiones por corrida, {SEEDS} semillas (kilómetros)")
best = None
for name, method in (("descenso con reinicios", descend_tours), ("recocido", anneal_tour)):
    orders = [method(dist, seed, STEPS) for seed in range(SEEDS)]
    lengths = [tour_length(o, dist) / 1000 for o in orders]
    print(f"  {name:23} mejor {min(lengths):5.2f}  mediana {statistics.median(lengths):5.2f}  peor {max(lengths):5.2f}")
    best = min(orders + ([best] if best else []), key=lambda o: tour_length(o, dist))
build = Path(__file__).parents[1] / "build"
build.mkdir(exist_ok=True)
draw_city(city, build / "recorrido.png", route=[nodes[i] for i in best + best[:1]], marks={"colegios": nodes},
          title="El mejor recorrido encontrado, en línea recta")
print("Mapa en build/recorrido.png")

# Para pensar: en el mejor recorrido, ¿se cruza alguna línea? ¿Por qué no podría,
# si ninguna inversión lo mejora? ¿Qué cambia si las distancias son por calles de un solo sentido?
