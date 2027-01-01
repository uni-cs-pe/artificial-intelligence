"""Laboratorio 4: N reinas con mínimos conflictos y el orden de las visitas con recocido.

En los apuntes cada vecina se evalúa completa. Aquí el trabajo es calcular solo
LO QUE CAMBIA, y con eso resolver problemas mucho más grandes.
"""

import math

import numpy as np


def min_conflicts(n, seed, max_steps=10_000):
    """N reinas, una por columna. Devuelve (filas, pasos), o (None, max_steps) si no llega.

    Empieza con filas al azar. En cada paso elige al azar una columna cuya reina
    esté en conflicto y la mueve a la fila donde menos la ataquen; entre filas
    iguales, al azar.
    """
    # TODO 1: con n = 200, recorrer todos los pares en cada paso es demasiado.
    # Lleven la cuenta de reinas por fila y por diagonal (r + c y r - c).
    raise NotImplementedError


def tour_length(order, dist):
    """Metros de recorrer `order` y volver al principio. `dist` es una matriz simétrica."""
    return float(sum(dist[a, b] for a, b in zip(order, order[1:] + order[:1])))


def reversal_change(order, i, j, dist):
    """Cuánto cambia `tour_length` si se invierte el tramo order[i..j], con i <= j e incluidos los dos.

    Tiene que costar lo mismo con 10 visitas que con 10 mil.
    """
    # TODO 2: ¿qué tramos del recorrido cambian de verdad? ¿Y si se invierte todo?
    # ¿En qué paso usan que la matriz es simétrica?
    raise NotImplementedError


def starting_temperature(worse, accept):
    """La temperatura con la que los empeoramientos de `worse` se aceptan, en promedio, con probabilidad `accept`.

    `worse` tiene cambios de costo positivos; 0 < accept < 1. Error menor que 0.001 en la probabilidad.
    """
    # TODO 3: el promedio de exp(-d / T) crece con T. Eso permite buscarla partiendo un intervalo por la mitad.
    raise NotImplementedError


def anneal_tour(dist, seed, steps, accept=0.5, last=0.001):
    """Recocido sobre el orden de las visitas. Devuelve el mejor orden que vio, como lista.

    Empieza en un orden al azar. La temperatura inicial sale de
    `starting_temperature` con unos 200 tramos al azar; de ahí baja, siempre por el
    mismo factor, hasta `last` veces la inicial. Vecina: invertir un tramo al azar.
    """
    # TODO 4: sumen los cambios; no recalculen el largo completo en cada paso.
    raise NotImplementedError


def descend_tours(dist, seed, steps):
    """Para comparar: baja con la primera inversión que mejore y, si se atasca, parte de otro orden. Ya está hecha.

    Gasta como máximo `steps` inversiones evaluadas, las mismas que `anneal_tour`.
    """
    rng, n = np.random.default_rng(seed), len(dist)
    best, best_length, used = None, math.inf, 0
    while used < steps:
        order = [int(x) for x in rng.permutation(n)]
        improved = True
        while improved and used < steps:
            improved = False
            for i in range(n - 1):
                for j in range(i + 1, n):
                    used += 1
                    if reversal_change(order, i, j, dist) < -1e-9:
                        order[i:j + 1] = order[i:j + 1][::-1]
                        improved = True
                    if used >= steps:
                        break
                if used >= steps:
                    break
        length = tour_length(order, dist)
        if length < best_length:
            best, best_length = order, length
    return best
