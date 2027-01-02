"""Cuentas que el capítulo sigue a mano: los factores, una consulta, un ciclo y noisy-OR."""

import itertools

from gas import GAS
from network import joint_table

T, F = True, False
SEEN = {"alarma": T, "llamada": F}


def worlds_of_the_query() -> list[tuple[dict[str, bool], list[float], float]]:
    """Los mundos compatibles con SEEN: cada uno con sus cinco factores y su producto."""
    return [(w, [GAS.given_parents(x, w) for x in GAS.names], p) for w, p in joint_table(GAS)
            if all(w[v] == value for v, value in SEEN.items())]


def cycle() -> dict[tuple[bool, bool], float]:
    """Ana quiere ir si va Beto; Beto quiere ir si no va Ana. El producto de las dos tablas."""
    ana = {T: 0.9, F: 0.1}                                # P(va Ana | va Beto o no)
    beto = {T: 0.1, F: 0.9}                               # P(va Beto | va Ana o no)
    return {(a, b): (ana[b] if a else 1 - ana[b]) * (beto[a] if b else 1 - beto[a])
            for a, b in itertools.product([T, F], repeat=2)}


def noisy_or(alone: dict[str, float], leak: float, present: set[str]) -> float:
    """P(efecto | causas presentes). `alone[c]` es P(efecto | solo c) y `leak`, P(efecto | ninguna)."""
    silent = 1 - leak
    for c in sorted(present):
        silent *= (1 - alone[c]) / (1 - leak)             # la probabilidad de que c no alcance
    return 1 - silent


def main() -> None:
    print(" ".join(f"{x:>8}" for x in GAS.names[:3]) + "   producto de los cinco factores")
    total = {T: 0.0, F: 0.0}
    for w, factors, p in sorted(worlds_of_the_query(), key=lambda row: not row[0]["fuga"]):
        total[w["fuga"]] += p
        cells = " ".join(f"{'sí' if w[x] else 'no':>8}" for x in GAS.names[:3])
        print(f"{cells}   {' x '.join(f'{q:.2f}' for q in factors)} = {p:.6f}")
    z = total[T] + total[F]
    print(f"con fuga {total[T]:.6f}   sin fuga {total[F]:.6f}   suma {z:.6f}   P(fuga | e) = {total[T] / z:.3f}")

    table = cycle()
    print("\nProductos con un ciclo:", "  ".join(f"{p:.2f}" for p in table.values()), f"  suman {sum(table.values()):.2f}")

    alarm = GAS.cpt["alarma"]
    alone = {"fuga": alarm[T, F], "replica": alarm[F, T]}
    both = noisy_or(alone, alarm[F, F], {"fuga", "replica"})
    print(f"\nAlarma con las dos causas: {both:.3f} con noisy-OR, {alarm[T, T]:.2f} en la tabla")


if __name__ == "__main__":
    main()
