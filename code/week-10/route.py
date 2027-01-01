"""¿Sigue abierta la ruta de los bomberos al hospital? Una red de 55 variables en Pisco.

El sismo y los reportes son simulados; las probabilidades del modelo, inventadas.
"""

import heapq

import numpy as np

from factors import Work, variable_elimination
from mundo import City, load_pisco, shake
from network import Network
from sampling import likelihood_weighting, rejection_sampling

SEED = 56
HARD_HIT = 0.3                           # P(sector golpeado)
BLOCKED = {True: 0.35, False: 0.10}      # P(tramo bloqueado | sector golpeado o no)
SAYS = {True: 0.80, False: 0.15}         # P(reporte dice bloqueado | bloqueado o no)


def fastest(city: City, start: int, goal: int) -> list[int]:
    """Costo uniforme, de la semana 1."""
    best, parent, frontier = {start: 0.0}, {start: None}, [(0.0, start)]
    while frontier:
        t, a = heapq.heappop(frontier)
        if a == goal:
            path = [a]
            while parent[path[-1]] is not None:
                path.append(parent[path[-1]])
            return path[::-1]
        if t > best[a]:
            continue
        for b, step in city.neighbors(a):
            if t + step < best.get(b, float("inf")):
                best[b], parent[b] = t + step, a
                heapq.heappush(frontier, (t + step, b))
    raise ValueError("no hay ruta")


def route_network(n: int) -> Network:
    """golpeado -> bi (tramo bloqueado) -> ri (reporte), y ai: abierta hasta el tramo i."""
    parents: dict[str, tuple[str, ...]] = {"golpeado": ()}
    cpt: dict[str, dict] = {"golpeado": {(): HARD_HIT}}
    for i in range(1, n + 1):
        b, r, a = f"b{i}", f"r{i}", f"a{i}"
        parents[b], cpt[b] = ("golpeado",), {(v,): p for v, p in BLOCKED.items()}
        parents[r], cpt[r] = (b,), {(v,): p for v, p in SAYS.items()}
        if i == 1:
            parents[a], cpt[a] = (b,), {(True,): 0.0, (False,): 1.0}
        else:
            parents[a] = (f"a{i - 1}", b)
            cpt[a] = {(u, v): float(u and not v) for u in (True, False) for v in (True, False)}
    return Network(parents, cpt)


def in_order(n: int) -> list[str]:
    """Tramo por tramo, y el sector al final."""
    out = []
    for i in range(1, n + 1):
        out += [f"b{i}"] + ([f"a{i - 1}"] if i > 1 else [])
    return out + ["golpeado"]


def by_formula(reports: list[bool]) -> tuple[float, float]:
    """(P(abierta | reportes), P(reportes)) sin red: dado el sector, los tramos son independientes."""
    opened = seen = 0.0
    for hit, p in ((True, HARD_HIT), (False, 1 - HARD_HIT)):
        all_open = any_state = p
        for r in reports:
            says = {b: SAYS[b] if r else 1 - SAYS[b] for b in (True, False)}
            all_open *= (1 - BLOCKED[hit]) * says[False]
            any_state *= BLOCKED[hit] * says[True] + (1 - BLOCKED[hit]) * says[False]
        opened += all_open
        seen += any_state
    return opened / seen, seen


def case(seed: int) -> tuple[list[bool], list[bool]]:
    """(tramos bloqueados, reportes) de la ruta de siempre después del sismo simulado."""
    before = load_pisco()
    start = before.places_of("bomberos")[0].node
    goal = next(p.node for p in before.places if p.name == "Hospital de Pisco")
    path = fastest(before, start, goal)
    after = shake(before, seed)
    blocked = [b not in after.streets[a] for a, b in zip(path, path[1:])]
    rng = np.random.default_rng(seed)
    return blocked, [bool(rng.random() < SAYS[b]) for b in blocked]


def main() -> None:
    blocked, reports = case(SEED)
    n = len(reports)
    net = route_network(n)
    evidence = {f"r{i}": r for i, r in enumerate(reports, 1)}
    print(f"Tramos: {n}. Bloqueados de verdad: {sum(blocked)}. Reportes de bloqueo: {sum(reports)}")
    print(f"Variables: {len(net.names)}. Mundos: {2 ** len(net.names):.1e}. Números en la red: {net.size()}")
    exact, seen = by_formula(reports)
    work = Work()
    p = variable_elimination(net, f"a{n}", evidence, in_order(n), work)
    unread = [f"r{i}" for i in range(1, n + 1)]
    print(f"P(ruta abierta) sin reportes: {variable_elimination(net, f'a{n}', {}, unread + in_order(n)):.4f}")
    print(f"P(ruta abierta | reportes):   {p:.6f}   por fórmula {exact:.6f}")
    print(f"Productos: {work.products}. Factor mayor: {work.biggest} filas")
    print(f"P(reportes) = {seen:.1e}")
    rng = np.random.default_rng(0)
    q, kept = rejection_sampling(net, f"a{n}", evidence, 10_000, rng)
    print(f"Rechazo, 10,000 muestras: quedan {kept}")
    for size in (1_000, 10_000):
        q, effective = likelihood_weighting(net, f"a{n}", evidence, size, np.random.default_rng(0))
        print(f"Likelihood weighting, {size:6,} muestras: {q:.6f}   equivalen a {effective:.0f}")


if __name__ == "__main__":
    main()
