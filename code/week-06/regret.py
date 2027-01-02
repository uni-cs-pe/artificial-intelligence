"""UCB1 tirada por tirada, y cómo crece la pérdida."""

import math

import numpy as np

from bandits import CHANCES, ucb1

SEED = 0


def pulls(total: int, seed: int = SEED, c: float = math.sqrt(2)) -> list[dict]:
    """Por cada tirada: promedios y bonificaciones antes de elegir, qué palanca se usó y qué pagó."""
    rng, wins, used, out = np.random.default_rng(seed), [0] * 3, [0] * 3, []
    for _ in range(total):
        arm, n = ucb1(wins, used, c), sum(used)
        scores = [None if k == 0 else [w / k, c * math.sqrt(math.log(n) / k)] for w, k in zip(wins, used)]
        paid = int(rng.random() < CHANCES[arm])
        out.append({"before": [wins[:], used[:]], "scores": scores, "arm": arm, "paid": paid})
        wins[arm] += paid
        used[arm] += 1
    return out


MARKS = (100, 300, 1000, 3000, 10_000, 30_000, 100_000)


def curve(c: float, marks=MARKS, runs: int = 200, seed: int = 0) -> list[float]:
    """Pérdida media en cada marca. Juega `runs` partidas a la vez, una por fila."""
    rng, chances, rows = np.random.default_rng(seed), np.array(CHANCES), np.arange(runs)
    wins, used, out = np.zeros((runs, 3)), np.zeros((runs, 3)), []
    for t in range(marks[-1]):
        if t < 3:
            arm = np.full(runs, t)
        else:
            arm = np.argmax(wins / used + c * np.sqrt(math.log(t) / used), axis=1)
        wins[rows, arm] += rng.random(runs) < chances[arm]
        used[rows, arm] += 1
        if t + 1 in marks:
            out.append(float((used @ (chances.max() - chances)).mean()))
    return out


def bound(n: int) -> float:
    """La cota de Auer, Cesa-Bianchi y Fischer (2002, teorema 1) para c = raíz de 2."""
    gaps = [max(CHANCES) - p for p in CHANCES]
    return 8 * sum(math.log(n) / g for g in gaps if g > 0) + (1 + math.pi**2 / 3) * sum(gaps)


if __name__ == "__main__":
    print("UCB1 con c = 1.41. Promedio + bonificación de cada palanca antes de tirar")
    for i, step in enumerate(pulls(10), 1):
        cells = "  ".join("   sin probar" if s is None else f"{s[0]:.2f} + {s[1]:.2f}" .rjust(13) for s in step["scores"])
        print(f"{i:2}  {cells}   usa la {step['arm'] + 1}: {'paga' if step['paid'] else 'no paga'}")
    print("\nPérdida media, 200 partidas")
    print(f"{'tiradas':24}" + "".join(f"{m:9,}" for m in MARKS))
    print(f"{'por turnos':24}" + "".join(f"{m * sum(max(CHANCES) - p for p in CHANCES) / 3:9,.0f}" for m in MARKS))
    for name, c in (("la mejor hasta ahora", 0), ("UCB1, c = 0.5", 0.5), ("UCB1, c = 1.41", math.sqrt(2))):
        print(f"{name:24}" + "".join(f"{v:9,.0f}" for v in curve(c)))
    print(f"{'cota del teorema':24}" + "".join(f"{bound(m):9,.0f}" for m in MARKS))
