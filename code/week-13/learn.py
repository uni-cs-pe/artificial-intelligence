"""Q-learning, SARSA y diferencias temporales, con tablas."""

import numpy as np

from world import World, exact_q, policy_value

GAMMA = 0.95
MAX_STEPS = 200


def epsilon_greedy(row: np.ndarray, epsilon: float, rng: np.random.Generator) -> int:
    """Con probabilidad epsilon, una acción al azar; si no, la mejor conocida."""
    if rng.random() < epsilon:
        return int(rng.integers(len(row)))
    return int(rng.choice(np.flatnonzero(row == row.max())))  # los empates, al azar


def q_learning(world: World, episodes: int, rng: np.random.Generator, eta: float | None = 0.2,
               epsilon: float = 0.1, gamma: float = GAMMA) -> tuple[np.ndarray, list[float]]:
    """Devuelve la tabla Q[s, a] y la suma de recompensas de cada episodio.

    Con eta=None, el learning rate baja con las visitas n al par: n ** -0.7.
    """
    Q, returns = np.zeros((len(world), 4)), []
    visits = np.zeros_like(Q)
    for _ in range(episodes):
        s, total = world.restart(), 0.0
        for _ in range(MAX_STEPS):
            a = epsilon_greedy(Q[s], epsilon, rng)
            reward, finished = world.act(a, rng)
            t = world.state
            target = reward if finished else reward + gamma * Q[t].max()
            visits[s, a] += 1
            Q[s, a] += (eta or visits[s, a] ** -0.7) * (target - Q[s, a])
            s, total = t, total + reward
            if finished:
                break
        returns.append(total)
    return Q, returns


def sarsa(world: World, episodes: int, rng: np.random.Generator, eta: float = 0.2,
          epsilon: float = 0.1, gamma: float = GAMMA) -> tuple[np.ndarray, list[float]]:
    """Como Q-learning, pero el objetivo usa la acción que de verdad se tomará."""
    Q, returns = np.zeros((len(world), 4)), []
    for _ in range(episodes):
        s, total = world.restart(), 0.0
        a = epsilon_greedy(Q[s], epsilon, rng)
        for _ in range(MAX_STEPS):
            reward, finished = world.act(a, rng)
            t = world.state
            b = epsilon_greedy(Q[t], epsilon, rng)
            target = reward if finished else reward + gamma * Q[t, b]
            Q[s, a] += eta * (target - Q[s, a])
            s, a, total = t, b, total + reward
            if finished:
                break
        returns.append(total)
    return Q, returns


def td_values(world: World, policy, episodes: int, rng: np.random.Generator, eta: float = 0.1,
              gamma: float = GAMMA) -> np.ndarray:
    """TD(0): estima el valor de una política fija mientras la sigue."""
    V = np.zeros(len(world))
    for _ in range(episodes):
        s = world.restart()
        for _ in range(MAX_STEPS):
            reward, finished = world.act(policy[s], rng)
            t = world.state
            V[s] += eta * (reward + (0 if finished else gamma * V[t]) - V[s])
            s = t
            if finished:
                break
    return V


def learn_model(world: World, steps: int, rng: np.random.Generator, gamma: float = GAMMA) -> np.ndarray:
    """Con modelo: actuar al azar, contar, estimar P y r, y resolver el MDP estimado."""
    n = len(world)
    count, total = np.zeros((4, n, n)), np.zeros((4, n))
    s = world.restart()
    for _ in range(steps):
        a = int(rng.integers(4))
        reward, finished = world.act(a, rng)
        count[a, s, world.state] += 1
        total[a, s] += reward
        s = world.restart() if finished else world.state
    tried = count.sum(axis=2)
    P = count / np.maximum(tried, 1)[:, :, None]  # lo que nunca se probó vale 0
    r = total / np.maximum(tried, 1)
    V = np.zeros(n)
    for _ in range(500):
        V = (r + gamma * P @ V).max(axis=0)
    return (r + gamma * P @ V).T


def main() -> None:
    world = World()
    exact = exact_q(world, GAMMA)
    best = policy_value(world, exact.argmax(axis=1), GAMMA)
    V = td_values(world, exact.argmax(axis=1), 2000, np.random.default_rng(0))
    print(f"TD con la política óptima, 2000 episodios: V(inicio) = {V[world.start]:.2f}; exacto {best:.2f}")
    print("Valor de la política aprendida, con 30 semillas")
    print(f"{'episodios':>9} {'eta':>12} {'mediana':>8} {'peor':>8} {'error de Q en el inicio':>25}")
    for episodes, eta in ((10, 0.2), (30, 0.2), (100, 0.2), (300, 0.2), (1000, 0.2), (3000, 0.2), (3000, None)):
        scores, errors = [], []
        for seed in range(30):
            Q, _ = q_learning(world, episodes, np.random.default_rng(seed), eta)
            scores.append(policy_value(world, Q.argmax(axis=1), GAMMA))
            errors.append(abs(Q[world.start].max() - best))
        print(f"{episodes:9} {eta or 'decreciente':>12} {np.median(scores):8.2f} {min(scores):8.2f} {np.median(errors):25.2f}")
    print(f"El valor óptimo desde el inicio es {best:.2f}")
    Q, _ = q_learning(world, 1000, np.random.default_rng(0))
    print("Semilla 0, 1000 episodios. Fila del inicio (norte, este, sur, oeste)")
    print("  aprendida " + " ".join(f"{x:6.2f}" for x in Q[world.start]))
    print("  exacta    " + " ".join(f"{x:6.2f}" for x in exact[world.start]))
    print(world.draw(Q.argmax(axis=1)))
    print("Con modelo, moviéndose al azar")
    for steps in (200, 1000, 5000):
        scores = [policy_value(world, learn_model(world, steps, np.random.default_rng(seed)).argmax(axis=1), GAMMA)
                  for seed in range(30)]
        print(f"  {steps:5} pasos: mediana {np.median(scores):6.2f}, peor {min(scores):6.2f}")


if __name__ == "__main__":
    main()
