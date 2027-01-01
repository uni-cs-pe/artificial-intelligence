"""La ciudad: un grafo de esquinas y calles con el tiempo de cada tramo."""

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

MAX_SPEED = 50 / 3.6
"""Velocidad máxima de una brigada, en metros por segundo (50 km/h)."""

DATA = Path(__file__).parent / "data"


@dataclass(frozen=True)
class Place:
    """Un lugar conocido y la esquina más cercana."""

    name: str
    kind: str
    node: int


@dataclass(frozen=True)
class City:
    """Una ciudad dirigida: `streets[a][b]` son los segundos para ir de `a` a `b`.

    Las esquinas se numeran desde 0. Una calle de doble sentido aparece dos
    veces. Una calle bloqueada por escombros no aparece.
    """

    positions: tuple[tuple[float, float], ...]
    streets: tuple[dict[int, float], ...]
    name: str = "ciudad"
    blocked: frozenset[tuple[int, int]] = field(default_factory=frozenset)
    avenues: frozenset[tuple[int, int]] = field(default_factory=frozenset)
    names: dict[tuple[int, int], str] = field(default_factory=dict)
    places: tuple[Place, ...] = ()

    def __len__(self) -> int:
        return len(self.positions)

    def neighbors(self, node: int) -> list[tuple[int, float]]:
        """Esquinas a las que se llega desde `node`, con su tiempo en segundos.

        Siempre en orden creciente de esquina, para que toda búsqueda sea
        reproducible.
        """
        return sorted(self.streets[node].items())

    def distance(self, a: int, b: int) -> float:
        """Distancia en línea recta entre dos esquinas, en metros."""
        (xa, ya), (xb, yb) = self.positions[a], self.positions[b]
        return float(np.hypot(xa - xb, ya - yb))

    def route_time(self, route: list[int]) -> float:
        """Tiempo de una ruta. Lanza ValueError si usa una calle que no existe."""
        total = 0.0
        for a, b in zip(route, route[1:]):
            if b not in self.streets[a]:
                raise ValueError(f"no se puede pasar de {a} a {b}")
            total += self.streets[a][b]
        return total

    def places_of(self, *kinds: str) -> list[Place]:
        """Los lugares de esos tipos: "hospital", "bomberos", "comisaría", "colegio"..."""
        return [p for p in self.places if p.kind in kinds]

    def street_name(self, a: int, b: int) -> str:
        """El nombre de la calle, o "calle sin nombre" si el mapa no lo tiene."""
        return self.names.get((a, b), "calle sin nombre")

    def save(self, path: str | Path) -> None:
        data = {
            "name": self.name,
            "positions": self.positions,
            "streets": [[a, b, t] for a, row in enumerate(self.streets) for b, t in sorted(row.items())],
            "blocked": sorted(self.blocked),
            "avenues": sorted(self.avenues),
            "names": [[a, b, n] for (a, b), n in sorted(self.names.items())],
            "places": [[p.name, p.kind, p.node] for p in self.places],
        }
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "City":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        streets: tuple[dict[int, float], ...] = tuple({} for _ in data["positions"])
        for a, b, t in data["streets"]:
            streets[a][b] = t
        return cls(
            positions=tuple((x, y) for x, y in data["positions"]),
            streets=streets,
            name=data["name"],
            blocked=frozenset((a, b) for a, b in data["blocked"]),
            avenues=frozenset((a, b) for a, b in data.get("avenues", [])),
            names={(a, b): n for a, b, n in data.get("names", [])},
            places=tuple(Place(*p) for p in data.get("places", [])),
        )


def generate_city(seed: int, rows: int = 12, cols: int = 12, damage: float = 0.15, block: float = 100.0) -> City:
    """Genera una ciudad de manzanas irregulares y le aplica un sismo.

    `damage` es la probabilidad de que una calle quede bloqueada. Las que
    quedan abiertas pueden ser más lentas, pero nunca más rápidas que
    MAX_SPEED: el tiempo de un tramo es al menos distancia / MAX_SPEED.
    """
    if rows < 2 or cols < 2:
        raise ValueError("la ciudad necesita al menos 2 filas y 2 columnas")
    if not 0 <= damage < 1:
        raise ValueError("damage debe estar en [0, 1)")
    rng = np.random.default_rng(seed)
    positions = []
    for r in range(rows):
        for c in range(cols):
            dx, dy = rng.uniform(-0.25, 0.25, size=2) * block
            positions.append((round(c * block + float(dx), 1), round(r * block + float(dy), 1)))

    streets: tuple[dict[int, float], ...] = tuple({} for _ in positions)
    blocked = set()
    for r in range(rows):
        for c in range(cols):
            a = r * cols + c
            for dr, dc in ((0, 1), (1, 0)):
                if r + dr >= rows or c + dc >= cols:
                    continue
                b = (r + dr) * cols + c + dc
                (xa, ya), (xb, yb) = positions[a], positions[b]
                meters = float(np.hypot(xa - xb, ya - yb))
                speed = MAX_SPEED * float(rng.uniform(0.3, 1.0))
                closed = rng.random() < damage
                one_way = rng.random() < 0.1
                if closed:
                    blocked.add((a, b))
                    continue
                # Se redondea hacia arriba: así la cota de velocidad se cumple exacta.
                seconds = float(np.ceil(meters / speed * 10) / 10)
                streets[a][b] = seconds
                if not one_way:
                    streets[b][a] = seconds
    return City(tuple(positions), streets, name=f"generada-{seed}", blocked=frozenset(blocked))


def load_pisco() -> City:
    """Pisco y San Andrés antes del sismo, con sus calles y lugares reales.

    © colaboradores de OpenStreetMap, ODbL. Ver data/README.md.
    """
    return City.load(DATA / "pisco.json")


def shake(city: City, seed: int, damage: float = 0.15, centers: int = 3, radius: float = 500.0) -> City:
    """Aplica un sismo simulado y devuelve otra ciudad, con calles bloqueadas y lentas.

    El daño no es parejo: hay `centers` zonas golpeadas, elegidas al azar. Lejos
    de ellas una calle se bloquea con probabilidad `damage`; en el centro de una
    zona, con el triple. Una avenida se bloquea la mitad de las veces que una
    calle angosta. Las que quedan abiertas tardan entre 1 y 3 veces más.
    """
    if not 0 <= damage < 1:
        raise ValueError("damage debe estar en [0, 1)")
    rng = np.random.default_rng(seed)
    points = np.array(city.positions)
    hit = points[rng.choice(len(points), size=centers, replace=False)]
    streets: tuple[dict[int, float], ...] = tuple({} for _ in points)
    blocked = set(city.blocked)
    pairs = sorted({(min(a, b), max(a, b)) for a, row in enumerate(city.streets) for b in row})
    for a, b in pairs:
        middle = (points[a] + points[b]) / 2
        near = float(np.exp(-((np.hypot(*(hit - middle).T) / radius) ** 2)).max()) if centers else 0.0
        chance = damage * (1 + 2 * near)
        if (a, b) in city.avenues or (b, a) in city.avenues:
            chance /= 2
        slower = 1 + 2 * near * float(rng.random())
        if rng.random() < chance:
            blocked.add((a, b))
            continue
        for x, y in ((a, b), (b, a)):
            if y in city.streets[x]:
                streets[x][y] = float(np.ceil(city.streets[x][y] * slower * 10) / 10)
    return replace(city, streets=streets, blocked=frozenset(blocked))
