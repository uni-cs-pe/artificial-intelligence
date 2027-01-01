"""La red del capítulo: réplica, rotura, fuga, alarma y llamada. Números inventados."""

from network import Network, joint_table, probability, query

T, F = True, False

GAS = Network(
    {"replica": (), "rotura": ("replica",), "fuga": ("rotura",), "alarma": ("fuga", "replica"),
     "llamada": ("fuga",)},
    {
        "replica": {(): 0.1},
        "rotura": {(T,): 0.3, (F,): 0.02},
        "fuga": {(T,): 0.6, (F,): 0.01},
        "alarma": {(T, T): 0.98, (T, F): 0.95, (F, T): 0.4, (F, F): 0.02},
        "llamada": {(T,): 0.7, (F,): 0.05},
    },
)

EVIDENCE = [
    {}, {"alarma": T}, {"alarma": T, "llamada": T}, {"alarma": T, "llamada": F},
    {"alarma": T, "replica": T}, {"alarma": T, "replica": F},
    {"alarma": T, "replica": T, "llamada": T},
]


def main() -> None:
    print(f"Números en la red: {GAS.size()}. En la conjunta: {2 ** len(GAS.names) - 1}")
    world = {"replica": F, "rotura": F, "fuga": T, "alarma": T, "llamada": T}
    print(f"P(no réplica, no rotura, fuga, alarma, llamada) = {probability(GAS, world):.6f}")
    print(f"Suma de los {len(joint_table(GAS))} mundos: {sum(p for _, p in joint_table(GAS)):.6f}")
    print(f"{'evidencia':32} {'P(fuga | e)':>12}")
    for e in EVIDENCE:
        label = ", ".join(x if v else f"no {x}" for x, v in e.items()) or "ninguna"
        print(f"{label:32} {query(GAS, 'fuga', e):12.3f}")


if __name__ == "__main__":
    main()
