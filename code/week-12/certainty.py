"""Cuánto vale la certeza: el promedio antes y después, y la radio medida en minutos."""

import math

from utility import BRIDGE, SAFE, expected, linear, urgent


def equal_minutes(utility: float) -> float:
    """La demora segura que vale lo mismo que esa utilidad urgente."""
    return 10 * math.sqrt(-utility)


def with_radio(wait: float) -> float:
    """Utilidad urgente si se pierden `wait` minutos en preguntar y después se elige ruta."""
    return sum(p * max(urgent(wait + m), urgent(wait + SAFE[0][1])) for p, m in BRIDGE)


def longest_wait(steps: int = 60) -> float:
    """Los minutos de radio que dejan igual que salir sin preguntar, por bisección."""
    low, high, now = 0.0, 60.0, max(expected(SAFE, urgent), expected(BRIDGE, urgent))
    for _ in range(steps):
        middle = (low + high) / 2
        low, high = (middle, high) if with_radio(middle) > now else (low, middle)
    return low


if __name__ == "__main__":
    print(f"utilidad urgente del promedio del puente: {urgent(expected(BRIDGE)):.2f}")
    print(f"promedio de la utilidad urgente:         {expected(BRIDGE, urgent):.2f}")
    print(f"el puente vale como una demora segura de {equal_minutes(expected(BRIDGE, urgent)):.1f} minutos")
    print(f"por la radio se pagarían hasta {longest_wait():.1f} minutos; con la lineal, "
          f"{sum(p * max(linear(m), -30) for p, m in BRIDGE) + 28:.1f}")
