"""Exacto frente a aproximado en la ruta de Pisco. Corre cuando tools.py está completo."""

from pathlib import Path

import numpy as np

from factors import Work, variable_elimination
from growth import cost, grid, star
from network import Network
from route import SEED, case, route_network
from sampling import likelihood_weighting, rejection_sampling
from tools import gibbs, greedy_order, relevant_variables

print("Filas del factor mayor")
for name, net, x in (("estrella de 15", star(15), "h1"), ("cuadrícula de 6 x 6", grid(6), "c55")):
    in_order = [v for v in net.names if v != x]
    print(f"  {name:20} en el orden de la red: {cost(net, x, in_order).biggest:6}   "
          f"greedy: {cost(net, x, greedy_order(net, x, {})).biggest}")

# ¿Golpeó el sismo a este sector? Se sabe solo por los reportes de sus tramos.
_, reports = case(SEED)
full = route_network(len(reports))
evidence = {f"r{i}": r for i, r in enumerate(reports, 1)}
keep = relevant_variables(full, "golpeado", evidence)
net = Network({v: full.parents[v] for v in full.names if v in keep}, full.cpt)
for name, network in (("completa", full), ("solo lo relevante", net)):
    work = Work()
    exact = variable_elimination(network, "golpeado", evidence, greedy_order(network, "golpeado", evidence), work)
    print(f"Red {name:18} {len(network.names):3} variables  P(golpeado | reportes) = {exact:.4f}  productos {work.products}")

methods = {
    "rechazo": lambda n, rng: rejection_sampling(net, "golpeado", evidence, n, rng)[0],
    "likelihood weighting": lambda n, rng: likelihood_weighting(net, "golpeado", evidence, n, rng)[0],
    "Gibbs": lambda n, rng: gibbs(net, "golpeado", evidence, n, rng),
}
sizes, seeds = (30, 100, 300, 1000), range(10)
table = {}
print("\nError típico con 10 semillas. Sin muestras útiles, se responde 0.5")
print(f"{'muestras':>22} " + " ".join(f"{n:7}" for n in sizes))
for name, method in methods.items():
    table[name] = []
    for n in sizes:
        answers = np.nan_to_num([method(n, np.random.default_rng(s)) for s in seeds], nan=0.5)
        table[name].append(float(np.sqrt(((answers - exact) ** 2).mean())))
    print(f"{name:>22} " + " ".join(f"{e:7.4f}" for e in table[name]))

import matplotlib.pyplot as plt  # noqa: E402

fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
for name, values in table.items():
    ax.loglog(sizes, values, marker="o", label=name)
ax.set(xlabel="muestras", ylabel="error típico", title="P(golpeado | reportes)")
ax.legend()
Path("build").mkdir(exist_ok=True)
fig.savefig("build/errores.png", dpi=120)
print("Gráfico en build/errores.png")

# Para pensar: ¿la regla greedy siempre encuentra un orden mejor que el escrito a mano?
# Una pasada de Gibbs cuesta más que una muestra ponderada. Midan el
# tiempo de cada método y comparen el error a igual tiempo, no a igual número.
