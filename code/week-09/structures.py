"""Las tres estructuras de tres nodos: qué cambia al observar el del medio."""

from network import Network, query

T, F = True, False

# Réplica fuerte -> tubería rota -> fuga de gas
CHAIN = Network(
    {"replica": (), "rotura": ("replica",), "fuga": ("rotura",)},
    {"replica": {(): 0.1}, "rotura": {(T,): 0.3, (F,): 0.02}, "fuga": {(T,): 0.6, (F,): 0.01}},
)
# Alarma <- fuga de gas -> llamada de un vecino
COMMON_CAUSE = Network(
    {"fuga": (), "alarma": ("fuga",), "llamada": ("fuga",)},
    {"fuga": {(): 0.05}, "alarma": {(T,): 0.95, (F,): 0.05}, "llamada": {(T,): 0.7, (F,): 0.05}},
)
# Fuga de gas -> alarma <- réplica fuerte, que sacude el sensor
COMMON_EFFECT = Network(
    {"fuga": (), "replica": (), "alarma": ("fuga", "replica")},
    {"fuga": {(): 0.05}, "replica": {(): 0.1},
     "alarma": {(T, T): 0.98, (T, F): 0.95, (F, T): 0.4, (F, F): 0.02}},
)

CASES = [
    ("Cadena: réplica -> rotura -> fuga", CHAIN, "fuga", "replica", "rotura"),
    ("Causa común: alarma <- fuga -> llamada", COMMON_CAUSE, "alarma", "llamada", "fuga"),
    ("Efecto común: fuga -> alarma <- réplica", COMMON_EFFECT, "fuga", "replica", "alarma"),
]


def main() -> None:
    for title, net, x, y, z in CASES:
        print(title)
        print(f"   P({x}) = {query(net, x):.3f}        P({x} | {y}) = {query(net, x, {y: T}):.3f}")
        print(f"   P({x} | {z}) = {query(net, x, {z: T}):.3f}"
              f"   P({x} | {z}, {y}) = {query(net, x, {z: T, y: T}):.3f}")


if __name__ == "__main__":
    main()
