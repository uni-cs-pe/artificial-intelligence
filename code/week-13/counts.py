"""Qué tan bueno es un modelo contado: lo que nunca se probó y lo que promete."""

import numpy as np

from learn import GAMMA, learn_model
from world import World, exact_q, policy_value


def tries(world: World, steps: int, rng: np.random.Generator) -> np.ndarray:
    """Cuántas veces probó cada par (estado, acción) el mismo paseo al azar de `learn_model`."""
    count, s = np.zeros((len(world), 4), dtype=int), world.restart()
    for _ in range(steps):
        a = int(rng.integers(4))
        _, finished = world.act(a, rng)
        count[s, a] += 1
        s = world.restart() if finished else world.state
    return count[~np.array(world.ends)]


def main() -> None:
    world = World()
    print(f"El óptimo desde el inicio es {exact_q(world, GAMMA)[world.start].max():.2f}. Medianas de 30 semillas")
    print(f"{'pasos':>6} {'pares sin probar':>17} {'lo que promete el modelo':>25} {'lo que da su política':>22}")
    for steps in (200, 1000, 5000):
        missing, promised, real = [], [], []
        for seed in range(30):
            count = tries(world, steps, np.random.default_rng(seed))
            Q = learn_model(world, steps, np.random.default_rng(seed))
            missing.append((count == 0).sum())
            promised.append(Q[world.start].max())
            real.append(policy_value(world, Q.argmax(axis=1), GAMMA))
        print(f"{steps:6} {np.median(missing):8.1f} de {count.size:<5} {np.median(promised):25.2f} {np.median(real):22.2f}")


if __name__ == "__main__":
    main()
