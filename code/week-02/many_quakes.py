"""La misma comparación con los 30 sismos simulados de la semana 1."""

import statistics

from city_astar import compare
from mundo import load_pisco, shake

QUAKES = 30


def measure() -> tuple[list[dict], list[dict]]:
    """Resultados de cada sismo, separados en los que tienen ruta y los que no."""
    before = load_pisco()
    runs = [compare(shake(before, seed)) for seed in range(QUAKES)]
    return [r for r in runs if r["A*"].path], [r for r in runs if not r["A*"].path]


def main() -> None:
    solved, isolated = measure()
    print(f"Sismos: {QUAKES}. Con ruta: {len(solved)}")
    print(f"{'':15} {'expandidas':>22} {'exceso sobre la mejor':>24}")
    print(f"{'método':15} {'mediana':>10} {'% de c.u.':>11} {'mediana':>12} {'peor':>6} {'óptimas':>9}")
    for name in solved[0]:
        expanded = [len(r[name].expanded) for r in solved]
        share = [100 * len(r[name].expanded) / len(r["Costo uniforme"].expanded) for r in solved]
        excess = [100 * (r[name].cost / r["Costo uniforme"].cost - 1) for r in solved]
        print(f"{name:15} {statistics.median(expanded):10.0f} {statistics.median(share):10.0f}% "
              f"{statistics.median(excess):11.1f}% {max(excess):5.0f}% {sum(e < 1e-9 for e in excess):9}")
    share = sorted(100 * len(r["A*"].expanded) / len(r["Costo uniforme"].expanded) for r in solved)
    print(f"A* expande entre {share[0]:.0f} % y {share[-1]:.0f} % de lo que expande costo uniforme")
    same = sum(len(r["A*"].expanded) == len(r["Costo uniforme"].expanded) for r in isolated)
    print(f"Sin ruta: {len(isolated)} sismos; en {same} de ellos A* expande lo mismo que costo uniforme")


if __name__ == "__main__":
    main()
