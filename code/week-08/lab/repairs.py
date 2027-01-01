"""Tres programas cortos. Cada uno tiene UN error, de una o dos líneas: encontrarlo, explicarlo y corregirlo."""

import heapq
import math


def cheapest(start, goal, neighbors):
    """El costo de la ruta más barata, con costo uniforme. None si no hay ruta."""
    frontier, best = [(0, start)], {start: 0}
    while frontier:
        cost, node = heapq.heappop(frontier)
        if cost > best[node]:
            continue
        for b, step in neighbors(node):
            if b == goal:
                return cost + step
            if cost + step < best.get(b, math.inf):
                best[b] = cost + step
                heapq.heappush(frontier, (cost + step, b))
    return None


def propagate(domains, constraints):
    """AC-3. `domains` es {variable: conjunto}; `constraints`, {(x, y): función(vx, vy)} en los dos sentidos.

    Devuelve los dominios reducidos, sin modificar los que recibe.
    """
    domains = {x: set(values) for x, values in domains.items()}
    pending = list(constraints)
    while pending:
        x, y = pending.pop()
        allowed = constraints[x, y]
        keep = {a for a in domains[x] if any(allowed(a, b) for b in domains[y])}
        if keep != domains[x]:
            domains[x] = keep
            pending += [(z, w) for z, w in constraints if z == x]
    return domains


def alphabeta(node, maximizing, alpha=-math.inf, beta=math.inf):
    """El valor de un árbol: un número es una hoja; una lista, un nodo con hijos."""
    if not isinstance(node, list):
        return node
    value = -math.inf if maximizing else math.inf
    for child in node:
        result = alphabeta(child, not maximizing, alpha, beta)
        if maximizing:
            value = max(value, result)
            beta = min(beta, value)
        else:
            value = min(value, result)
            alpha = max(alpha, value)
        if alpha >= beta:
            break
    return value
