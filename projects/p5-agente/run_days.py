"""Muchos días simulados en Pisco, contra la línea base: python run_days.py [días]"""

import sys
from collections import Counter

import numpy as np

from evaluation import baseline, evaluate, people_share
from mundo import generate_scenario, load_pisco, shake
from yanapay.agent import mean_interval, respond, share_by_group, why_not

days = int(sys.argv[1]) if len(sys.argv) > 1 else 20
before = load_pisco()
ours, simple = [], []
for seed in range(days):
    scenario = generate_scenario(shake(before, seed), seed, incidents=30, brigades=4)
    ours.append((scenario, evaluate(scenario, respond(scenario, seed))))
    simple.append((scenario, evaluate(scenario, baseline(scenario))))


def distance_group(scenario, call):
    """¿La emergencia está cerca de alguna base? 1500 metros en línea recta."""
    near = min(scenario.city.distance(b.base, call.node) for b in scenario.brigades)
    return "a menos de 1500 m" if near < 1500 else "a 1500 m o más"


a = [people_share(*d) for d in ours]
b = [people_share(*d) for d in simple]
low, high = mean_interval(np.subtract(a, b), seed=0)
print(f"{days} días simulados. Personas atendidas: yanapay {np.mean(a):.1%}, línea base {np.mean(b):.1%}")
print(f"Diferencia por día: {np.mean(np.subtract(a, b)):+.1%}, intervalo de 95 %: [{low:+.1%}, {high:+.1%}]")
for name, group in (("distancia", distance_group), ("tipo", lambda s, c: c.skill)):
    print(f"\nPor {name}")
    x, y = share_by_group(ours, group), share_by_group(simple, group)
    for g in x:
        print(f"  {g:20} yanapay {x[g]:6.1%}   línea base {y[g]:6.1%}")
print("\nPor qué no se atendió:", dict(Counter(
    why_not(s, o, c.id) for s, o in ours for c in s.incidents if c.id not in o).most_common()))
