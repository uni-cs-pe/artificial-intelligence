"""Efectos comunes: causas que se reemplazan, causas que se necesitan, avisos y datos elegidos."""

import numpy as np

from network import Network, query
from structures import COMMON_EFFECT

T, F = True, False

# La sala está a oscuras si se fue la luz en la zona O si se quemó el foco
EITHER = Network({"corte": (), "foco": (), "oscuras": ("corte", "foco")},
                 {"corte": {(): 0.2}, "foco": {(): 0.1},
                  "oscuras": {(T, T): 1.0, (T, F): 0.95, (F, T): 0.9, (F, F): 0.01}})
# Con generador de respaldo, suelen hacer falta las DOS cosas: corte y generador malogrado
BOTH = Network({"corte": (), "generador": (), "oscuras": ("corte", "generador")},
               {"corte": {(): 0.3}, "generador": {(): 0.2},
                "oscuras": {(T, T): 0.9, (T, F): 0.1, (F, T): 0.05, (F, F): 0.05}})
# El efecto común de structures.py, con alguien que avisa que oyó la alarma
WITH_NEIGHBOR = Network({**COMMON_EFFECT.parents, "aviso": ("alarma",)},
                        {**COMMON_EFFECT.cpt, "aviso": {(T,): 0.8, (F,): 0.05}})
# Un foco con dos interruptores: cada uno cambia su estado
SWITCHES = Network({"uno": (), "dos": (), "foco": ("uno", "dos")},
                   {"uno": {(): 0.5}, "dos": {(): 0.5},
                    "foco": {(T, T): 0.0, (T, F): 1.0, (F, T): 1.0, (F, F): 0.0}})

BLOCKED, INJURED = 0.2, 0.1       # independientes entre sí
VISIT, VISIT_ANYWAY = 0.9, 0.05   # se visita si hay algo; a veces, aunque no haya nada


def visited_streets(n: int, seed: int):
    """Calles simuladas: bloqueada, con heridos y visitada por la brigada."""
    rng = np.random.default_rng(seed)
    blocked, injured = rng.random(n) < BLOCKED, rng.random(n) < INJURED
    return blocked, injured, rng.random(n) < np.where(blocked | injured, VISIT, VISIT_ANYWAY)


def injured_rates(blocked, injured, keep) -> tuple[float, float]:
    """Fracción con heridos entre las bloqueadas y entre las abiertas, solo con las filas `keep`."""
    return float(injured[keep & blocked].mean()), float(injured[keep & ~blocked].mean())


def main() -> None:
    for title, net, x in (("Basta una causa", EITHER, "foco"), ("Hacen falta las dos", BOTH, "generador")):
        print(f"{title}: P({x}) = {query(net, x):.3f}   a oscuras: {query(net, x, {'oscuras': T}):.3f}"
              f"   y además hubo corte: {query(net, x, {'oscuras': T, 'corte': T}):.3f}")
    net = WITH_NEIGHBOR
    print("\nSin ver la alarma, solo con un aviso")
    print(f"   P(fuga | aviso) = {query(net, 'fuga', {'aviso': T}):.3f}"
          f"   P(fuga | aviso, replica) = {query(net, 'fuga', {'aviso': T, 'replica': T}):.3f}")
    print(f"\nFoco encendido: {query(SWITCHES, 'foco'):.2f}   con el uno arriba: {query(SWITCHES, 'foco', {'uno': T}):.2f}"
          f"   con los dos arriba: {query(SWITCHES, 'foco', {'uno': T, 'dos': T}):.2f}")
    blocked, injured, visited = visited_streets(200_000, seed=0)
    print("\nCalles con heridos       bloqueadas  abiertas")
    for title, keep in (("todas", np.ones_like(visited)), ("solo las visitadas", visited)):
        a, b = injured_rates(blocked, injured, keep)
        print(f"{title:22} {a:12.3f} {b:9.3f}   ({int(keep.sum()):,} calles)")


if __name__ == "__main__":
    main()
