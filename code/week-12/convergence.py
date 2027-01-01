"""Cuántos barridos hacen falta: la cota, lo medido y las otras variantes."""

import numpy as np

from grid import GAMMA, make_grid
from mdp import in_place_sweep, policy_iteration, value_iteration


def random_map(seed: int, rows: int, cols: int) -> tuple[str, ...]:
    rng = np.random.default_rng(seed)
    cells = rng.choice([".", "#", "X"], size=(rows, cols), p=[0.82, 0.13, 0.05])
    cells[0, -1], cells[-1, 0] = "H", "I"
    return tuple("".join(row) for row in cells)


def errors(mdp, gamma: float, sweeps: int) -> tuple[list[float], list[float]]:
    """Error máximo después de cada barrido, síncrono y en el mismo arreglo."""
    _, exact, _ = policy_iteration(mdp, gamma)
    a = b = np.zeros(len(exact))
    out = ([], [])
    for _ in range(sweeps + 1):
        out[0].append(float(np.abs(a - exact).max()))
        out[1].append(float(np.abs(b - exact).max()))
        a, b = (mdp.P * (mdp.R + gamma * a)).sum(axis=2).max(axis=0), in_place_sweep(mdp, b, gamma)
    return out


def main() -> None:
    sync, same = errors(make_grid().mdp, GAMMA, 40)
    print("barrido   síncrono   mismo arreglo   cota")
    for k in (0, 1, 2, 3, 5, 10, 20, 40):
        print(f"{k:7} {sync[k]:10.4f} {same[k]:15.4f} {sync[0] * GAMMA**k:6.2f}")
    print("Una cuadrícula de 15 x 20, con 30 mapas al azar")
    print(f"{'gamma':>6} {'barridos de valores':>22} {'políticas evaluadas':>22}")
    for gamma in (0.5, 0.9, 0.99):
        runs = []
        for seed in range(30):
            mdp = make_grid(random_map(seed, 15, 20)).mdp
            runs.append((len(value_iteration(mdp, gamma)[1]) - 1, len(policy_iteration(mdp, gamma)[2])))
        a, b = np.array(runs).T
        print(f"{gamma:6} {f'{np.median(a):.0f} (máx. {a.max()})':>22} {f'{np.median(b):.0f} (máx. {b.max()})':>22}")


if __name__ == "__main__":
    main()
