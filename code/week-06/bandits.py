"""¿Qué palanca probar? Explorar y aprovechar, con tres máquinas que pagan 0 o 1."""

import math

import numpy as np

CHANCES = [0.45, 0.55, 0.60]
PULLS, SEEDS = 1000, 200


def ucb1(wins, pulls, c: float = math.sqrt(2)) -> int:
    """La palanca con mayor promedio más bonificación. Primero, las que nunca se probaron."""
    for arm, n in enumerate(pulls):
        if n == 0:
            return arm
    log = math.log(sum(pulls))
    return max(range(len(pulls)), key=lambda i: wins[i] / pulls[i] + c * math.sqrt(log / pulls[i]))


def greedy(wins, pulls) -> int:
    return ucb1(wins, pulls, 0)


def in_turns(wins, pulls) -> int:
    return sum(pulls) % len(pulls)


def play(rule, rng, pulls_total: int = PULLS) -> list[int]:
    """Cuántas veces se usó cada palanca."""
    wins, pulls = [0] * len(CHANCES), [0] * len(CHANCES)
    for _ in range(pulls_total):
        arm = rule(wins, pulls)
        pulls[arm] += 1
        wins[arm] += rng.random() < CHANCES[arm]
    return pulls


def regret(pulls) -> float:
    """Lo que se dejó de ganar, en promedio, frente a usar siempre la mejor."""
    return sum(n * (max(CHANCES) - p) for n, p in zip(pulls, CHANCES))


RULES = {
    "por turnos": in_turns,
    "la mejor hasta ahora": greedy,
    "UCB1, c = 0.5": lambda w, n: ucb1(w, n, 0.5),
    "UCB1, c = 1.41": ucb1,
}

if __name__ == "__main__":
    print(f"Palancas que pagan con probabilidad {CHANCES}. {PULLS} tiradas, {SEEDS} semillas")
    print(f"{'regla':22}{'pérdida media':>14}{'pérdida, peor':>15}{'usa la mejor':>14}")
    for name, rule in RULES.items():
        runs = [play(rule, np.random.default_rng(s)) for s in range(SEEDS)]
        losses = [regret(r) for r in runs]
        print(f"{name:22}{np.mean(losses):14.1f}{max(losses):15.1f}{np.mean([r[-1] for r in runs]) / PULLS:14.0%}")
