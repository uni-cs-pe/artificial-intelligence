"""La misma experiencia, dos tablas: las actualizaciones de Q-learning y de SARSA a mano.

Dos celdas al borde, A y B. Avanzar lleva de A a B y de B a la salida. En B
también se puede caer.
"""

import numpy as np

GAMMA = 0.9
AHEAD, FALL = 0, 1
SCRIPT = (AHEAD, FALL, AHEAD, FALL)  # lo que salió sorteado en B en cada episodio


def updates(choices, eta=0.5) -> list[tuple]:
    """Filas (episodio, celda, acción en B, objetivo Q-learning, objetivo SARSA, tablas).

    Cada tabla es [A avanzar, B avanzar, B caer]. Las dos ven los mismos pasos.
    Con eta=None, el learning rate baja con las visitas: n ** -0.7.
    """
    tables, visits, rows = {"Q-learning": np.zeros(3), "SARSA": np.zeros(3)}, np.zeros(3), []
    for episode, choice in enumerate(choices, 1):
        future = {"Q-learning": tables["Q-learning"][1:].max(), "SARSA": tables["SARSA"][1 + choice]}
        last = 10.0 if choice == AHEAD else -20.0
        for entry, targets in ((0, {m: -1 + GAMMA * v for m, v in future.items()}),
                               (1 + choice, {m: last for m in tables})):
            visits[entry] += 1
            for method, Q in tables.items():
                Q[entry] += (eta or visits[entry] ** -0.7) * (targets[method] - Q[entry])
            rows.append((episode, "A" if entry == 0 else "B", choice, *targets.values(), *(Q.copy() for Q in tables.values())))
    return rows


def main() -> None:
    print(f"{'':12}{'Q-learning':^33}{'SARSA':^33}")
    print("ep. paso    " + "  objetivo  A,avan  B,avan B,caer" * 2)
    for episode, cell, choice, one, two, Q, S in updates(SCRIPT):
        step = f"{cell} {'caer' if cell == 'B' and choice == FALL else 'avanza'}"
        print(f"{episode:2}  {step:8}" + "".join(f"{goal:10.3f} {T[0]:7.3f} {T[1]:7.3f} {T[2]:6.1f}" for goal, T in ((one, Q), (two, S))))
    rng = np.random.default_rng(0)
    *_, Q, S = updates((rng.random(200000) < 0.1).astype(int), eta=None)[-1]
    print("Con una caída de cada diez, 200000 episodios y eta decreciente: el valor de avanzar en A")
    print(f"  Q-learning {Q[0]:.2f}   SARSA {S[0]:.2f}")


if __name__ == "__main__":
    main()
