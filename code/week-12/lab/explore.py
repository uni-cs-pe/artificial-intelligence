"""La política según el tiempo que queda. Corre cuando deadline.py está completo."""

import numpy as np

from deadline import arrival_problem, finite_horizon, modified_policy_iteration, simulate
from grid import GAMMA, make_grid

MAP = ("...H",
       ".#X.",
       "....",
       "I.#.")

grid = make_grid(MAP)
start, goal = grid.index("I"), grid.index("H")
problem, final = arrival_problem(grid.mdp, [goal])
V, policy = finite_horizon(problem, 14, final)

print("Mayor probabilidad de llegar al hospital según los pasos que quedan")
for k in (4, 5, 6, 7, 8, 10, 12, 14):
    print(f"  {k:2} pasos: {V[k, start]:.3f}")
for k in (3, 14):
    print(f"Qué hacer si quedan {k} pasos")
    print(grid.draw(policy[k]))

rng = np.random.default_rng(12)
runs = [goal in simulate(problem, policy, start, rng) for _ in range(2000)]
print(f"En 2000 recorridos simulados llega {np.mean(runs):.3f}; el cálculo da {V[14, start]:.3f}")

print("Vueltas de la iteración de políticas modificada")
for sweeps in (1, 2, 5, 20, 100):
    print(f"  {sweeps:3} barridos por vuelta: {modified_policy_iteration(grid.mdp, GAMMA, sweeps)[2]:3} vueltas")

# Para pensar: ¿en qué celda cambia la acción cuando queda poco tiempo, y por qué?
# Multipliquen vueltas por barridos: ¿cuál fue el trabajo total en cada caso?
