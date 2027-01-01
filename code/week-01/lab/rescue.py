"""Laboratorio 1: una sola búsqueda, tres fronteras y un estado con memoria.

En los apuntes cada búsqueda es una función aparte. Aquí se escribe UNA, que
recibe la frontera como argumento: cambiar la frontera cambia el algoritmo.
"""

import heapq
from collections import deque

# Cada frontera guarda pares (elemento, costo). pop() devuelve uno de esos pares.


class Queue:
    """Sale el que entró primero."""

    def __init__(self):
        self.items = deque()

    def push(self, item, cost):
        self.items.append((item, cost))

    def pop(self):
        return self.items.popleft()

    def __len__(self):
        return len(self.items)


class Stack:
    """Sale el que entró último."""

    # TODO 1: los mismos cuatro métodos que Queue.
    def push(self, item, cost):
        raise NotImplementedError


class PriorityQueue:
    """Sale el de menor costo; entre costos iguales, el que entró primero."""

    # TODO 2: los mismos cuatro métodos, con heapq. El elemento puede ser algo
    # que Python no sabe ordenar: heapq nunca debe llegar a compararlo.
    def push(self, item, cost):
        raise NotImplementedError


def search(start, is_goal, successors, frontier):
    """Devuelve (camino, costo, expandidos). Sin solución: (None, inf, expandidos).

    `frontier` llega vacía. `successors(s)` da una lista de (sucesor, costo del paso).
    """
    # TODO 3: guardar en la frontera el par (estado, padre) con su costo
    # acumulado. Un estado recibe su padre al SACARLO; si ya tenía, se salta.
    # ¿Por qué esa regla sirve a la vez para las tres fronteras?
    raise NotImplementedError


def medicine_problem(city, start, depots, goal):
    """Ir de start a goal pasando antes por algún depósito de medicinas.

    Devuelve (estado inicial, is_goal, successors). Un estado es el par
    (esquina, ¿tengo las medicinas?). Se recogen al llegar a cualquier depósito,
    también si start ya es uno, y no se pierden.
    """
    # TODO 4
    raise NotImplementedError
