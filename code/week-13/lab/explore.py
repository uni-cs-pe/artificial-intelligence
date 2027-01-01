"""El experimento de parámetros y la tabla contra las features. Corre con generalize.py completo."""

import numpy as np

from generalize import experiment, linear_q_learning
from learn import GAMMA, q_learning
from world import World, exact_q, policy_value

SEEDS = list(range(10))
ETAS, EPSILONS = [0.05, 0.2, 0.8], [0.02, 0.1, 0.4]

world = World()
print("Expected SARSA, 200 episodios, 10 semillas: mediana (peor) de la política sin explorar")
print("  eta " + "".join(f"  epsilon {e:<8}" for e in EPSILONS))
values = experiment(world, ETAS, EPSILONS, SEEDS, 200)
for eta, row in zip(ETAS, values):
    print(f"{eta:5} " + "".join(f"  {np.median(v):6.2f} ({v.min():6.2f}) " for v in row))

OPEN = (".......H",) + ("." * 8,) * 6 + ("I.......",)
WALL = (".......H",) + ("." * 8,) * 3 + (".#######",) + ("." * 8,) * 2 + (".......I",)
for name, rows in (("Campo abierto de 8 x 8", OPEN), ("Con un muro que obliga a rodear", WALL)):
    big = World(rows, {"H": 50.0})
    best = policy_value(big, exact_q(big, GAMMA).argmax(axis=1), GAMMA)
    print(f"{name}: lo mejor posible es {best:.2f}")
    for episodes in (10, 30, 100, 500):
        table, linear = [], []
        for seed in SEEDS:
            table.append(policy_value(big, q_learning(big, episodes, np.random.default_rng(seed))[0].argmax(axis=1), GAMMA))
            linear.append(policy_value(big, linear_q_learning(big, episodes, np.random.default_rng(seed)).argmax(axis=1), GAMMA))
        print(f"  {episodes:4} episodios: tabla {np.median(table):7.2f}   features {np.median(linear):7.2f}")

# Para pensar: ¿por qué sumar un número por fila y otro por columna
# alcanza en el campo abierto y no con el muro?
# ¿Qué feature agregarían? ¿Cambia la conclusión sobre eta y epsilon con otras semillas?
