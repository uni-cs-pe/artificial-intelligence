"""Dos rutas, una segura y una incierta: la utilidad decide cuál se prefiere."""

from collections.abc import Callable

type Lottery = list[tuple[float, float]]  # pares (probabilidad, minutos)

SAFE: Lottery = [(1.0, 30)]
BRIDGE: Lottery = [(0.8, 20), (0.2, 60)]


def linear(minutes: float) -> float:
    """Cada minuto pesa igual."""
    return -minutes


def urgent(minutes: float) -> float:
    """Cada minuto pesa más que el anterior: una demora larga es muy grave."""
    return -((minutes / 10) ** 2)


def expected(lottery: Lottery, utility: Callable[[float], float] = lambda m: m) -> float:
    return sum(p * utility(m) for p, m in lottery)


def ask_first(utility: Callable[[float], float]) -> float:
    """Utilidad esperada si antes de salir se sabe por radio cómo está el puente."""
    return sum(p * max(utility(m), expected(SAFE, utility)) for p, m in BRIDGE)


if __name__ == "__main__":
    print(f"{'ruta':8} {'minutos':>8} {'lineal':>8} {'urgente':>8}")
    for name, lottery in (("segura", SAFE), ("puente", BRIDGE)):
        print(f"{name:8} {expected(lottery):8.1f} {expected(lottery, linear):8.1f} {expected(lottery, urgent):8.1f}")
    print("Valor de preguntar por radio")
    for name, u in (("lineal", linear), ("urgente", urgent)):
        now = max(expected(SAFE, u), expected(BRIDGE, u))
        print(f"{name:8} sin preguntar {now:6.1f}   preguntando {ask_first(u):6.1f}   vale {ask_first(u) - now:.1f}")
