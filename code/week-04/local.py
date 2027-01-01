"""Búsqueda local: mejorar una solución completa con cambios pequeños.

Siempre se MINIMIZA un costo. Un problema tiene cuatro funciones: `random(rng)`
da una solución cualquiera, `cost(s)` la evalúa, `neighbors(s)` lista sus
vecinas y `random_neighbor(s, rng)` elige una al azar, todas con igual probabilidad.
"""

import math
from dataclasses import dataclass, field

import numpy as np


class Stop(Exception):
    """Se acabó el presupuesto o se llegó al costo que no se puede mejorar."""


@dataclass
class Meter:
    """Evalúa soluciones, las cuenta y recuerda la mejor. Así todos los métodos gastan lo mismo."""

    problem: object
    budget: int
    goal: float = -math.inf
    used: int = 0
    best: object = None
    best_cost: float = math.inf
    history: list = field(default_factory=list)

    def __call__(self, state) -> float:
        if self.used == self.budget:
            raise Stop
        self.used += 1
        value = self.problem.cost(state)
        if value < self.best_cost:
            self.best, self.best_cost = state, value
            self.history.append((self.used, value))
            if value <= self.goal:
                raise Stop
        return value


def run(method, problem, budget: int, seed: int, goal: float = -math.inf, **options) -> Meter:
    meter = Meter(problem, budget, goal)
    try:
        method(problem, meter, np.random.default_rng(seed), **options)
    except Stop:
        pass
    return meter


def descend(problem, meter, rng, start=None, sideways: int = 0):
    """Pasa a la mejor vecina mientras mejore. Acepta hasta `sideways` pasos seguidos sin mejorar ni empeorar."""
    state = problem.random(rng) if start is None else start
    value, flat = meter(state), 0
    while True:
        options = problem.neighbors(state)
        values = [meter(s) for s in options]
        lowest = min(values)
        flat = flat + 1 if lowest == value else 0
        if lowest > value or flat > sideways:
            return state, value
        ties = [s for s, v in zip(options, values) if v == lowest]
        state, value = ties[int(rng.integers(len(ties)))], lowest


def restarts(problem, meter, rng, sideways: int = 0):
    """Descenso desde un inicio al azar, una y otra vez, hasta agotar el presupuesto."""
    while True:
        descend(problem, meter, rng, sideways=sideways)


def random_search(problem, meter, rng):
    """La línea base: evaluar soluciones al azar y quedarse con la mejor."""
    while True:
        meter(problem.random(rng))


def anneal(problem, meter, rng, hot: float, cold: float, trace=None):
    """Recocido simulado: la temperatura baja de `hot` a `cold` multiplicándose siempre por lo mismo."""
    state = problem.random(rng)
    value = meter(state)
    while True:
        temperature = hot * (cold / hot) ** (meter.used / meter.budget)
        if trace:
            trace(meter.used, temperature, state, value)
        candidate = problem.random_neighbor(state, rng)
        change = meter(candidate) - value
        if change <= 0 or rng.random() < math.exp(-change / temperature):
            state, value = candidate, value + change


def genetic(problem, meter, rng, size: int = 40, mutation: float = 0.3, crossover: bool = True):
    """Una población de soluciones. Cada hija sale de dos madres elegidas por torneo, con cruce y mutación."""
    people = [problem.random(rng) for _ in range(size)]
    costs = [meter(s) for s in people]

    def pick():
        """Torneo: de tres al azar, la de menor costo."""
        return people[min((int(i) for i in rng.integers(size, size=3)), key=lambda i: costs[i])]

    while True:
        elite = min(range(size), key=lambda i: costs[i])  # la mejor pasa sin cambios
        young, young_costs = [people[elite]], [costs[elite]]
        while len(young) < size:
            child = problem.cross(pick(), pick(), rng) if crossover else pick()
            if not crossover or rng.random() < mutation:
                child = problem.random_neighbor(child, rng)
            young.append(child)
            young_costs.append(meter(child))
        people, costs = young, young_costs
