"""Una decisión con cuatro supuestos: cuántas raciones cocinar en un comedor.

Mañana llegarán 60, 80 o 120 personas. Cada ración cuesta 4 y cada persona
atendida vale 10. Los números son inventados.
"""

import numpy as np

PEOPLE = (60, 80, 120)
P = (0.3, 0.4, 0.3)
COST, VALUE = 4, 10


def payoff(cooked: int, people: int) -> int:
    return VALUE * min(cooked, people) - COST * cooked


def worst(cooked: int) -> int:
    return min(payoff(cooked, n) for n in PEOPLE)


def average(cooked: int, p: tuple[float, ...] = P) -> float:
    return sum(q * payoff(cooked, n) for q, n in zip(p, PEOPLE))


def best(score) -> int:
    return max(PEOPLE, key=score)


def after_counting(days: int, rng: np.random.Generator) -> int:
    """Cuenta cuántos días llegó cada cantidad y decide con esas frecuencias."""
    seen = tuple(rng.multinomial(days, P) / days)
    return best(lambda c: average(c, seen))


def main() -> None:
    print("se cocinan   llegan 60  llegan 80  llegan 120   el peor caso   promedio")
    for c in PEOPLE:
        print(f"{c:10} " + "".join(f"{payoff(c, n):11}" for n in PEOPLE) + f"{worst(c):15}{average(c):11.0f}")
    print(f"Si se sabe que llegan 120: {best(lambda c: payoff(c, 120))}. Peor caso: {best(worst)}. Promedio: {best(average)}.")
    print("Sin probabilidades, contando días: cuántas veces se elige cada cantidad, en 10000 repeticiones")
    for days in (5, 30, 200):
        rng = np.random.default_rng(16)
        picks = [after_counting(days, rng) for _ in range(10000)]
        print(f"  {days:3} días: " + "  ".join(f"{c}: {picks.count(c) / 10000:5.1%}" for c in PEOPLE))


if __name__ == "__main__":
    main()
