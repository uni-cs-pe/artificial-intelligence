"""Un camión para el que doblar cuesta: la esquina sola no alcanza como estado."""

from mundo import load_pisco
from search import uniform_cost

TURN = 3  # minutos que toma doblar
# Cada calle: (destino, minutos, dirección en la que se avanza).
STREETS = {
    "S": [("A", 1, "este"), ("B", 2, "norte")],
    "A": [("X", 1, "norte")],
    "B": [("X", 1, "este")],
    "X": [("G", 2, "este")],
    "G": [],
}


def with_heading(state):
    """Estado: (esquina, dirección en la que se llegó)."""
    corner, heading = state
    return [((b, h), t + (TURN if heading not in (None, h) else 0)) for b, t, h in STREETS[corner]]


def corner_only():
    """Lo que pasa si de cada esquina se guarda solo la llegada más barata."""
    arrival = {"S": (0, None, "S")}
    for corner in "SABX":  # el grafo no tiene ciclos: este orden visita cada esquina ya completa
        cost, heading, path = arrival[corner]
        for (b, h), step in with_heading((corner, heading)):
            if b not in arrival or cost + step < arrival[b][0]:
                arrival[b] = (cost + step, h, path + b)
    return arrival


def main() -> None:
    arrival = corner_only()
    print(f"Estado = esquina               camino {'-'.join(arrival['G'][2])}  {arrival['G'][0]} minutos"
          f"  (llega a X con {arrival['X'][0]})")
    r = uniform_cost(("S", None), lambda s: s[0] == "G", with_heading)
    print(f"Estado = (esquina, dirección)  camino {'-'.join(c for c, _ in r.path)}  {r.cost:.0f} minutos"
          f"  (llega a X con {uniform_cost(('S', None), lambda s: s == ('X', 'este'), with_heading).cost:.0f})")

    city = load_pisco()
    (xs, ys) = zip(*city.positions)
    width, height = max(xs) - min(xs), max(ys) - min(ys)
    print("\nPisco: cuántos estados tiene cada modelo")
    print(f"{'la esquina':44} {len(city):>14,}")
    print(f"{'la esquina y la calle por la que se llegó':44} {sum(map(len, city.streets)):>14,}")
    print(f"{'las esquinas de dos camiones':44} {len(city) ** 2:>14,}")
    print(f"{'el metro cuadrado y una de 8 direcciones':44} {int(width * height) * 8:>14,}")


if __name__ == "__main__":
    main()
