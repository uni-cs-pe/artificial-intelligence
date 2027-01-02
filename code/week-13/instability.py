"""Dos celdas y un solo peso: la segunda vale el doble que la primera, por construcción.

Toda recompensa es 0, así que w = 0 es la respuesta exacta. Las cuentas están
escritas para este ejemplo: V(primera) = w y V(segunda) = 2w.
"""

GAMMA, ETA = 0.95, 0.1


def weights(variant: str, rounds: int, w: float = 1.0) -> list[float]:
    """El peso después de cada vuelta. En "tabla", el valor de la primera celda."""
    history, second = [w], 2 * w
    for _ in range(rounds):
        if variant == "tres juntas":      # solo se actualiza la primera, con 2w en el objetivo
            w += ETA * (GAMMA * 2 * w - w)
        elif variant == "on-policy":      # también la segunda, tantas veces como se pasa por ella
            w += ETA * (GAMMA * 2 * w - w)
            w += ETA * 2 * (0 - 2 * w)    # de la segunda se sale con 0; su feature vale 2
        elif variant == "retorno real":   # el objetivo es lo que de verdad se recibió: 0
            w += ETA * (0 - w)
        elif variant == "tabla":          # cada celda tiene su número; el de la segunda no se toca
            w += ETA * (GAMMA * second - w)
        history.append(w)
    return history


VARIANTS = ("tres juntas", "on-policy", "retorno real", "tabla")


def main() -> None:
    print("Valor de la primera celda después de cada vuelta; el correcto es 0")
    print(f"{'vuelta':>6} " + " ".join(f"{name:>13}" for name in VARIANTS))
    runs = [weights(name, 100) for name in VARIANTS]
    for n in (0, 1, 2, 10, 50, 100):
        print(f"{n:6} " + " ".join(f"{run[n]:13.3f}" for run in runs))


if __name__ == "__main__":
    main()
