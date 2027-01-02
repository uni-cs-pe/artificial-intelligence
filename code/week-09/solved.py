"""Los ejercicios resueltos: la posta, la radio y las dos brigadas."""

import numpy as np

from reach import reachable, skeleton

FRIDGE = skeleton({"corte": (), "generador": (), "corriente": ("corte", "generador"), "puerta": (),
                   "fria": ("corriente", "puerta"), "termometro": ("fria",), "mensaje": ("termometro", "corriente")})
# Llamadas atendidas a tiempo, de cuántas
ON_TIME = {"Norte": {"cerca": (18, 20), "lejos": (48, 80)}, "Sur": {"cerca": (68, 80), "lejos": (10, 20)}}


def radio(knows: bool, seed: int = 0, n: int = 200_000) -> float:
    """Van por la ruta 0; solo una de tres está abierta. La radio dice que otra está cerrada.

    Con knows=True la operadora conoce las tres y elige una cerrada entre las otras dos.
    Con knows=False averiguó una de las otras dos al azar, y resultó cerrada.
    Devuelve qué tan seguido la abierta es la que no nombró.
    """
    rng = np.random.default_rng(seed)
    opened, coin = rng.integers(3, size=n), rng.integers(1, 3, size=n)
    named = np.where(opened == 0, coin, 3 - opened) if knows else coin
    valid = named != opened
    return float((opened[valid] == 3 - named[valid]).mean())


def rate(pairs) -> float:
    return sum(a for a, _ in pairs) / sum(b for _, b in pairs)


def main() -> None:
    print(f"La posta: {FRIDGE.size()} números, contra {2 ** len(FRIDGE.names) - 1}")
    for given in ({"fria"}, {"fria", "mensaje"}):
        apart = "termometro" not in reachable(FRIDGE, "corte", given)[0]
        print(f"   corte y termometro, dado {', '.join(sorted(given))}: {'separadas' if apart else 'no separadas'}")
    print(f"La radio: abierta la que no nombró, si sabe {radio(True):.3f}; si averiguó una al azar {radio(False):.3f}")
    print("Brigada    cerca   lejos   total   mitad y mitad")
    for name, rows in ON_TIME.items():
        near, far = (rate([rows[z]]) for z in ("cerca", "lejos"))
        print(f"{name:8} {near:7.3f} {far:7.3f} {rate(rows.values()):7.3f} {(near + far) / 2:15.3f}")


if __name__ == "__main__":
    main()
