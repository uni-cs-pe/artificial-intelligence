"""Entrenar con los nombres, escribir otros y revisar rutas dudosas. Corre con minimal.py completo."""

from collections import deque

import numpy as np

from minimal import NAMES, choose_weight, looks_ahead, measure, mixed, multi_head, spell, split_names, verify_route
from mundo import City, load_pisco, shake
from ngram import END, Bigram

rng = np.random.default_rng(15)
train, valid, test = split_names(NAMES, rng)
bigram = Bigram([spell(n) for n in train], sorted({END, *"".join(NAMES)}))
print(f"{len(train)} nombres para entrenar, {len(valid)} para validar, {len(test)} para probar; {len(bigram.words)} caracteres")
for w in (0.0, 0.5, 0.9, 1.0):
    print(f"peso {w}: perplejidad en entrenamiento {measure(bigram, mixed(bigram, w), train):.2f}, en validación {measure(bigram, mixed(bigram, w), valid):.2f}")
weight = choose_weight(bigram, valid, [i / 20 for i in range(20)])
print(f"Peso elegido: {weight}. Perplejidad en prueba: {measure(bigram, mixed(bigram, weight), test):.2f}")
print("Nombres inventados:", ", ".join("".join(bigram.generate(rng, 25)[:-1]) for _ in range(8)))

d = 8
Q, K, V, O = rng.normal(size=(4, d, d))
print("¿La atención con dos cabezas mira adelante?", looks_ahead(lambda X: multi_head(X, Q, K, V, O, 2), rng.normal(size=(6, d))))


def short_route(city: City, start: int, goal: int) -> tuple[list[int], float]:
    """BFS: la ruta con menos esquinas, que no tiene por qué ser la más rápida."""
    before, queue = {start: start}, deque([start])
    while queue and goal not in before:
        node = queue.popleft()
        for other, _ in city.neighbors(node):
            if other not in before:
                before[other] = node
                queue.append(other)
    if goal not in before:
        return [], 0.0
    route = [goal]
    while route[-1] != start:
        route.append(before[route[-1]])
    return route[::-1], city.route_time(route[::-1])


# El generador usa a veces el mapa de antes del sismo, a veces suma mal y a veces se salta una esquina.
before = load_pisco()
after = shake(before, seed=56)
hospital = next(p.node for p in after.places if p.name == "Hospital de Pisco")
accepted = 0
for i in range(12):
    start = int(rng.integers(len(after)))
    route, seconds = short_route(before if rng.random() < 0.4 else after, start, hospital)
    if route and rng.random() < 0.2:
        seconds *= 0.7
    if len(route) > 4 and rng.random() < 0.2:
        del route[2]
    problems = verify_route(after, start, hospital, route, seconds)
    accepted += not problems
    print(f"Ruta desde {start:4}, {seconds:4.0f} s:", "; ".join(problems) or "aceptada")
print(f"Aceptadas: {accepted} de 12")

# Para pensar: ¿alguna ruta aceptada podría ser mala? ¿Qué NO revisa verify_route?
