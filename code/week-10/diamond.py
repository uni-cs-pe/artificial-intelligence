"""Una segunda eliminación a mano, en los dos órdenes: ¿hubo partido, si Ana llegó a tiempo? Números inventados."""

import numpy as np

from factors import Factor, Work, multiply, node_factor, sum_out, variable_elimination, worlds
from network import Network, query

T, F = True, False
MATCH = Network(
    {"partido": (), "trafico": ("partido",), "lleno": ("partido",), "tarde": ("trafico", "lleno")},
    {"partido": {(): 0.2}, "trafico": {(T,): 0.8, (F,): 0.3}, "lleno": {(T,): 0.7, (F,): 0.2},
     "tarde": {(T, T): 0.9, (T, F): 0.6, (F, T): 0.5, (F, F): 0.1}},
)
ON_TIME = {"tarde": F}
PHI = Factor(("x", "y"), dict(zip([v for v, _ in worlds(("x", "y"))], (2, 1, 3, 4))))
PSI = Factor(("y", "z"), dict(zip([v for v, _ in worlds(("y", "z"))], (5, 1, 2, 3))))


def trace(order: list[str]) -> dict[str, Factor]:
    """Los factores que aparecen al eliminar en ese orden."""
    f = {x: node_factor(MATCH, x, ON_TIME) for x in MATCH.names}
    first, second = order
    g = sum_out(multiply(f[first], f["tarde"]), first)
    h = sum_out(multiply(f[second], g), second)
    return {**f, "g": g, "h": h, "last": multiply(f["partido"], h)}


def traffic_and_on_time(seed: int, n: int) -> list[dict]:
    """Likelihood weighting con tráfico = sí y tarde = no: cada muestra, su peso y la estimación hasta ahí."""
    rng, rows, total, yes = np.random.default_rng(seed), [], 0.0, 0.0
    for _ in range(n):
        match = bool(rng.random() < MATCH.cpt["partido"][()])
        full = bool(rng.random() < MATCH.cpt["lleno"][(match,)])
        a, b = MATCH.cpt["trafico"][(match,)], 1 - MATCH.cpt["tarde"][(T, full)]
        total, yes = total + a * b, yes + a * b * match
        rows.append({"partido": match, "lleno": full, "parts": [a, b], "weight": a * b, "estimate": yes / total})
    return rows


def text(f: Factor) -> str:
    return "  ".join("".join("+" if v else "-" for v in row) + f" {p:.4g}" for row, p in f.rows.items())


def main() -> None:
    joined = multiply(PHI, PSI)
    print("phi(x, y)  ", text(PHI))
    print("psi(y, z)  ", text(PSI))
    print("producto   ", text(joined))
    print("sin y      ", text(sum_out(joined, "y")))
    for order in (["trafico", "lleno"], ["lleno", "trafico"]):
        s, work = trace(order), Work()
        p = variable_elimination(MATCH, "partido", ON_TIME, order, work)
        print(f"\nPrimero {order[0]}, después {order[1]}")
        print(f"  {', '.join(s['g'].names):17}", text(s["g"]))
        print(f"  {', '.join(s['h'].names):17}", text(s["h"]))
        print(f"  {'por P(partido)':17}", text(s["last"]))
        print(f"  P(partido | a tiempo) = {p:.4f}   productos {work.products}   factor mayor {work.biggest} filas")
    both = {"trafico": T, "tarde": F}
    print("\nocho muestras con tráfico = sí y tarde = no")
    print("partido  lleno      peso                 estimación")
    for r in traffic_and_on_time(SEED, 8):
        print(f"{'si' if r['partido'] else 'no':7}  {'si' if r['lleno'] else 'no':5}  "
              f"{r['parts'][0]:.1f} x {r['parts'][1]:.1f} = {r['weight']:.2f} {r['estimate']:16.3f}")
    many = traffic_and_on_time(SEED, 20_000)[-1]["estimate"]
    print(f"Con 20,000 muestras: {many:.3f}   exacto: {query(MATCH, 'partido', both):.3f}")


SEED = 5

if __name__ == "__main__":
    main()
