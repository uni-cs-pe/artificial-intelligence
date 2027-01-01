"""Seguir a una persona en un piso de un edificio (simulado). Corre cuando tracker.py está completo."""

from pathlib import Path

import numpy as np

from building import building, draw, walk
from tracker import best_model, filter_with_gaps, particle_filter

STEPS, SEED = 40, 5
hmm = building()
states, seen = walk(hmm, STEPS, SEED)
exact = filter_with_gaps(hmm, seen)
print(f"{len(states)} pasos, {seen.count(None)} señales perdidas")
for t in (0, 9, 39):
    print(f"\nPaso {t + 1}. Señal: {'ninguna' if seen[t] is None else hmm.signals[seen[t]]}")
    print(draw(exact[t], states[t]))

print("\nPartículas: distancia media a la creencia exacta (0 = igual, 1 = nada en común), 10 semillas")
SIZES = (10, 30, 100, 300, 1000, 3000)
means = []
for n in SIZES:
    runs = [np.abs(particle_filter(hmm, seen, n, np.random.default_rng(s)) - exact).sum(axis=1).mean() / 2
            for s in range(10)]
    means.append(np.mean(runs))
    print(f"{n:6} {means[-1]:.3f}")

calm, nervous = building(stay=0.8), building(stay=0.05)
for steps in (10, 50, 200):
    right = sum(best_model([calm, nervous], walk(m, steps, seed)[1]) == i
                for i, m in enumerate((calm, nervous)) for seed in range(20))
    print(f"Con {steps:3} señales, acierta si la persona camina o casi no se mueve: {right} de 40")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

Path("build").mkdir(exist_ok=True)
plt.loglog(SIZES, means, marker="o")
plt.xlabel("partículas")
plt.ylabel("distancia media a la creencia exacta")
plt.savefig("build/particulas.png", dpi=120, bbox_inches="tight")
print("Gráfico en build/particulas.png")

# Para pensar: ¿cuántas partículas harían falta con diez pisos en vez de uno?
