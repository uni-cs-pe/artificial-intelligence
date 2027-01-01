"""La misma comparación con 30 sismos simulados: un solo caso puede engañar."""

import statistics

from city_search import compare
from mundo import load_pisco, shake

QUAKES = 30


def main() -> None:
    before = load_pisco()
    extra = {"BFS": [], "DFS": []}
    isolated = 0
    for seed in range(QUAKES):
        results = compare(shake(before, seed))
        best = results["Costo uniforme"]
        if best.path is None:
            isolated += 1
            continue
        for name in extra:
            extra[name].append(100 * (results[name].cost / best.cost - 1))
    print(f"Sismos: {QUAKES}. Sin ruta posible: {isolated}")
    print(f"{'exceso sobre la mejor ruta':28} {'mediana':>9} {'peor':>9} {'óptimas':>8}")
    for name, values in extra.items():
        optimal = sum(v < 1e-9 for v in values)
        print(f"{name:28} {statistics.median(values):8.0f}% {max(values):8.0f}% {optimal:4} de {len(values)}")


if __name__ == "__main__":
    main()
