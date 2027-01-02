"""Las tres reglas de probabilidad sobre una conjunta de ocho mundos, y una causa común contada con niños."""

NAMES = ("neblina", "choque", "demora")
T, F = True, False
# De cada 100 mañanas inventadas, cuántas fueron así (neblina, choque, demora)
MORNINGS = {(T, T, T): 6, (T, T, F): 2, (T, F, T): 8, (T, F, F): 4,
            (F, T, T): 4, (F, T, F): 1, (F, F, T): 12, (F, F, F): 63}
# 100 niños de 6 años y 100 de 10: (cuántos de cada 100 calzan grande, cuántos de cada 100 leen de corrido)
CHILDREN = {6: (10, 20), 10: (80, 90)}


def p(**known: bool) -> float:
    """P(known): sumar los mundos donde ocurre todo lo que se pide."""
    return sum(n for world, n in MORNINGS.items()
               if all(world[NAMES.index(x)] == v for x, v in known.items())) / 100


def given(x: str, **known: bool) -> float:
    """P(x = sí | known)."""
    return p(**{x: True}, **known) / p(**known)


def shoes_and_reading() -> tuple[dict[bool, float], dict[int, dict[bool, float]]]:
    """P(lee | calza grande o no): con todos los niños juntos, y en cada edad.

    Dentro de cada edad, el calzado y la lectura se reparten de manera independiente.
    """
    cells = {(age, big, reads): (b if big else 100 - b) * (r if reads else 100 - r) / 100
             for age, (b, r) in CHILDREN.items() for big in (T, F) for reads in (T, F)}

    def reading(ages, big):
        yes, no = (sum(cells[a, big, r] for a in ages) for r in (T, F))
        return yes / (yes + no)

    return ({big: reading(CHILDREN, big) for big in (T, F)},
            {age: {big: reading([age], big) for big in (T, F)} for age in CHILDREN})


def main() -> None:
    print(f"P(neblina) = {p(neblina=T):.2f}   P(demora) = {p(demora=T):.2f}   P(neblina, demora) = {p(neblina=T, demora=T):.2f}")
    print(f"P(neblina | demora) = {given('neblina', demora=T):.3f}   P(demora | neblina) = {given('demora', neblina=T):.3f}")
    print(f"Cadena: {p(neblina=T):.2f} x {given('choque', neblina=T):.2f} x {given('demora', neblina=T, choque=T):.2f}"
          f" = {p(neblina=T) * given('choque', neblina=T) * given('demora', neblina=T, choque=T):.2f}")
    print(f"Al revés: {p(demora=T):.2f} x {given('choque', demora=T):.3f} x {given('neblina', demora=T, choque=T):.2f}"
          f" = {p(demora=T) * given('choque', demora=T) * given('neblina', demora=T, choque=T):.2f}")
    together, by_age = shoes_and_reading()
    print("\nLeen de corrido      calza grande  calza chico")
    print(f"todos juntos         {together[T]:12.0%} {together[F]:12.0%}")
    for age, row in by_age.items():
        print(f"de {age:2} años           {row[T]:12.0%} {row[F]:12.0%}")


if __name__ == "__main__":
    main()
