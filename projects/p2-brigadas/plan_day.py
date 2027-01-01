"""Un día simulado en Pisco: python plan_day.py [semilla]"""

import sys

from mundo import generate_scenario, load_pisco, shake
from yanapay.dispatch import arrivals, improve, points, value
from yanapay.routes import time_matrix

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 56
city = shake(load_pisco(), seed)
scenario = generate_scenario(city, seed, incidents=20, brigades=4)
where = points(scenario)
times = time_matrix(city, where, where)
plan = improve(scenario, times, {}, seed=seed)

for b in scenario.brigades:
    order = plan.get(b.id, ())
    stops = ", ".join(f"{i} (min {t / 60:.0f})" for i, t in zip(order, arrivals(scenario, times, b.id, order)))
    print(f"Brigada {b.id} [{', '.join(sorted(b.skills))}]: {stops or 'sin salidas'}")
done = {i for order in plan.values() for i in order}
people = sum(c.people for c in scenario.incidents)
print(f"Atendidas {len(done)} de {len(scenario.incidents)} emergencias, "
      f"{sum(scenario.incidents[i].people for i in done)} de {people} personas. Valor: {value(scenario, times, plan):.1f}")
