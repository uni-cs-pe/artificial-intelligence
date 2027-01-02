"""El mismo callejón sin salida, mirado por cuatro: qué nota cada uno después de cada decisión.

No es una búsqueda: toma una asignación parcial ya hecha y corre AC-3 una vez sobre ella.
"""

from csp import CSP, ac3, different
from groups import crowded
from maps import NORTH, north_edges
from north import COLORS

TRIO = ("Lambayeque", "Cajamarca", "La Libertad")
STEPS = [("Piura", "rojo"), ("San Martín", "rojo"), ("Lambayeque", "verde"), ("Cajamarca", "azul")]


def after(assigned: dict) -> CSP:
    """El norte con las variables de `assigned` ya reducidas a un valor."""
    csp = CSP({x: [assigned[x]] if x in assigned else list(COLORS) for x in NORTH})
    for x, y in north_edges():
        csp.add(x, y, different)
    return csp


def checked(assigned: dict) -> dict:
    """Los dominios que deja forward checking: cada asignada recorta a sus vecinas."""
    csp = after(assigned)
    return {x: d if x in assigned else
            [a for a in d if all(rule(a, assigned[y]) for y, rule in csp.rules[x].items() if y in assigned)]
            for x, d in csp.domains.items()}


def cuts(assigned: dict) -> list[tuple]:
    """Lo que quita AC-3 a partir de lo que dejó forward checking: [(arco, perdidos, dominios), ...]."""
    csp, out = after(assigned), []
    csp.domains = checked(assigned)
    ac3(csp, lambda arc, lost, domains, queue: lost and out.append((arc, lost, domains)))
    return out


def letters(domain) -> str:
    return "".join(a[0] for a in domain) or "∅"


if __name__ == "__main__":
    assigned: dict = {}
    print(f"{'después de':17} {'trío':22} {'grupo':7} {'AC-3':7} forward checking")
    for x, a in STEPS:
        assigned[x] = a
        domains = checked(assigned)
        notes = [crowded(domains, TRIO), ac3(after(assigned))[0] is None, not all(domains.values())]
        trio = " ".join(f"{y[:4].strip()}:{letters(domains[y])}" for y in TRIO)
        print(f"{x + '=' + a:17} {trio:22} " + " ".join(f"{'falla' if n else 'sigue':7}" for n in notes).rstrip())
    print("\nLa otra rama: San Martín=verde y Lambayeque=verde")
    assigned = {"Piura": "rojo", "San Martín": "verde", "Lambayeque": "verde"}
    start = checked(assigned)
    print("forward checking deja  " + "  ".join(f"{x}:{letters(d)}" for x, d in start.items() if x not in assigned))
    for (x, y), lost, domains in cuts(assigned):
        print(f"{x} -> {y}: {x} pierde {letters(lost)} y queda {letters(domains[x])}")
