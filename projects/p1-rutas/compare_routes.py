"""Costo uniforme y A* en 200 viajes por Pisco: python compare_routes.py [semilla]"""

import statistics
import sys

import numpy as np

from mundo import load_pisco, shake
from yanapay.routes import astar, uniform_cost

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 56
city = shake(load_pisco(), seed)
rng = np.random.default_rng(seed)
trips = []
while len(trips) < 200:
    a, b = (int(n) for n in rng.integers(len(city), size=2))
    blind = uniform_cost(city, a, b)
    if blind and a != b:
        trips.append((blind, astar(city, a, b)))

share = [informed.expanded / blind.expanded for blind, informed in trips]
print(f"{len(trips)} viajes con ruta, sismo simulado {seed}")
print("Esquinas expandidas, mediana. Costo uniforme:", statistics.median(b.expanded for b, _ in trips),
      " A*:", statistics.median(i.expanded for _, i in trips))
print(f"A* expande, respecto de costo uniforme: mediana {statistics.median(share):.0%}, "
      f"mejor {min(share):.0%}, peor {max(share):.0%}")
print("Rutas con otro tiempo:", sum(abs(b.time - i.time) > 1e-6 for b, i in trips))
