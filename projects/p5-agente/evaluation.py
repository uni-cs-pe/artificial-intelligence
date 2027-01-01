"""Cómo se evalúa un agente, y la línea base con la que se compara. Lo da el curso."""

from collections import deque
from dataclasses import dataclass

from mundo import City, Scenario


@dataclass(frozen=True)
class Stop:
    """Una parada: la emergencia y las esquinas por las que se llega, desde donde estaba la brigada."""

    incident: int
    nodes: tuple[int, ...]


Response = dict[int, tuple[Stop, ...]]
"""Lo que decide un agente: para cada brigada, sus paradas en orden."""

Outcome = dict[int, float]
"""Lo que pasó: para cada emergencia atendida, el segundo en que llegó la brigada."""


def evaluate(scenario: Scenario, response: Response) -> Outcome:
    """Sigue las rutas calle por calle. Lanza ValueError si la respuesta no se puede cumplir."""
    outcome: Outcome = {}
    for b, stops in response.items():
        brigade = scenario.brigades[b]
        clock, here = 0.0, brigade.base
        for stop in stops:
            call = scenario.incidents[stop.incident]
            if stop.incident in outcome:
                raise ValueError(f"la emergencia {call.id} se atiende dos veces")
            if call.skill not in brigade.skills:
                raise ValueError(f"la brigada {b} no sabe atender la emergencia {call.id}")
            if stop.nodes[0] != here or stop.nodes[-1] != call.node:
                raise ValueError(f"la ruta a la emergencia {call.id} no empieza o no termina donde debe")
            clock += scenario.city.route_time(list(stop.nodes))
            if clock > call.deadline:
                raise ValueError(f"la brigada {b} llega tarde a la emergencia {call.id}")
            outcome[call.id] = clock
            clock, here = clock + call.service, call.node
    return outcome


def people_share(scenario: Scenario, outcome: Outcome) -> float:
    """Qué parte de las personas recibió ayuda, de 0 a 1."""
    total = sum(c.people for c in scenario.incidents)
    return sum(scenario.incidents[i].people for i in outcome) / total if total else 1.0


def _fewest_blocks(city: City, start: int, goal: int) -> tuple[int, ...] | None:
    parent, frontier = {start: None}, deque([start])
    while frontier:
        node = frontier.popleft()
        if node == goal:
            path = []
            while node is not None:
                path.append(node)
                node = parent[node]
            return tuple(path[::-1])
        for b, _ in city.neighbors(node):
            if b not in parent:
                parent[b] = node
                frontier.append(b)
    return None


def baseline(scenario: Scenario) -> Response:
    """Lo que haría alguien con un mapa y sin planificar.

    La brigada que se desocupa primero va a la emergencia pendiente más cercana en
    línea recta que pueda atender a tiempo, por el camino con menos cuadras.
    """
    city = scenario.city
    clock = {b.id: 0.0 for b in scenario.brigades}
    here = {b.id: b.base for b in scenario.brigades}
    stops: dict[int, list[Stop]] = {b.id: [] for b in scenario.brigades}
    pending = {c.id: c for c in scenario.incidents}
    active = set(clock)
    while active:
        b = min(active, key=lambda x: (clock[x], x))
        options = [c for c in pending.values() if c.skill in scenario.brigades[b].skills]
        for call in sorted(options, key=lambda c: (city.distance(here[b], c.node), c.id)):
            path = _fewest_blocks(city, here[b], call.node)
            if path is None:
                continue
            arrival = clock[b] + city.route_time(list(path))
            if arrival <= call.deadline:
                stops[b].append(Stop(call.id, path))
                clock[b], here[b] = arrival + call.service, call.node
                del pending[call.id]
                break
        else:
            active.remove(b)
    return {b: tuple(s) for b, s in stops.items()}
