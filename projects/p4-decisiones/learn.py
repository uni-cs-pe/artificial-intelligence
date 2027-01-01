"""Cuánto se acerca Q-learning al óptimo según los episodios: python learn.py [semilla]"""

import sys

import numpy as np

from mundo import Patrol, generate_city
from yanapay.decide import policy_value, q_learning, value_iteration

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 56
city = generate_city(seed, 5, 5, damage=0.2)
mdp = Patrol(city, goal=len(city) - 1, danger=frozenset({7, 17}))
best = value_iteration(mdp)
print(f"{'episodios':>9} {'distancia al óptimo':>20} {'peor semilla':>13}")
for episodes in (30, 100, 300, 1000, 3000):
    gaps = []
    for s in range(5):
        q = q_learning(mdp, episodes, seed=s)
        policy = {x: max(mdp.actions(x), key=lambda a: q[x, a]) for x in mdp.states if mdp.actions(x)}
        gaps.append(float(np.mean((best - policy_value(mdp, policy))[list(policy)])))
    print(f"{episodes:9} {np.mean(gaps):20.2f} {max(gaps):13.2f}")
