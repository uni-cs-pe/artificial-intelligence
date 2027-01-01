"""Convierte una descarga de OpenStreetMap en pisco.json.

    python preparar.py descarga.json pisco.json

Solo hace falta para actualizar el mapa: el curso ya trae pisco.json. La descarga
se obtiene en https://overpass-turbo.eu con esta consulta:

[out:json][timeout:60];
(
  way["highway"~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link)$"](-13.735,-76.225,-13.690,-76.180);
  nwr["amenity"~"^(hospital|clinic|fire_station|police|school|marketplace)$"](-13.735,-76.225,-13.690,-76.180);
  nwr["leisure"="park"]["name"](-13.735,-76.225,-13.690,-76.180);
);
out body center;
>;
out skel qt;
"""

import json
import math
import sys
from collections import Counter

LAT0, LON0 = -13.7125, -76.2025
METERS = 111_320.0
AVENUES = ("motorway", "trunk", "primary", "secondary", "tertiary")
AVENUE_SPEED, STREET_SPEED = 50 / 3.6, 30 / 3.6
KINDS = {
    "hospital": "hospital", "clinic": "centro de salud", "fire_station": "bomberos",
    "police": "comisaría", "school": "colegio", "marketplace": "mercado", "park": "parque",
}


def project(lat: float, lon: float) -> tuple[float, float]:
    """Metros al este y al norte del centro. En 5 km, la Tierra es casi plana."""
    x = (lon - LON0) * METERS * math.cos(math.radians(LAT0))
    return round(x, 1), round((lat - LAT0) * METERS, 1)


def largest_component(edges: dict[int, dict[int, tuple]]) -> set[int]:
    """Las esquinas desde las que se llega a todas las demás del grupo y se vuelve."""
    back: dict[int, list[int]] = {n: [] for n in edges}
    for a, row in edges.items():
        for b in row:
            back[b].append(a)

    def reach(start, step):
        seen, stack = {start}, [start]
        while stack:
            for b in step(stack.pop()):
                if b not in seen:
                    seen.add(b)
                    stack.append(b)
        return seen

    left, best = set(edges), set()
    while left:
        n = min(left)
        group = reach(n, lambda a: edges[a]) & reach(n, lambda a: back[a])
        left -= group
        best = max(best, group, key=len)
    return best


def main(source: str, target: str) -> None:
    elements = json.load(open(source, encoding="utf-8"))["elements"]
    points = {e["id"]: project(e["lat"], e["lon"]) for e in elements if e["type"] == "node"}
    ways = [e for e in elements if e["type"] == "way" and "highway" in e.get("tags", {})]

    # Esquinas: los puntos que comparten dos vías y los extremos de cada vía.
    uses = Counter(n for w in ways for n in w["nodes"])
    corners = {n for n, k in uses.items() if k > 1}
    corners |= {w["nodes"][i] for w in ways for i in (0, -1)}

    edges: dict[int, dict[int, tuple]] = {n: {} for n in corners}
    for w in ways:
        tags = w["tags"]
        avenue = tags["highway"].startswith(AVENUES)
        speed = AVENUE_SPEED if avenue else STREET_SPEED
        oneway = tags.get("oneway", "yes" if tags.get("junction") == "roundabout" else "no")
        start, meters = w["nodes"][0], 0.0
        for p, q in zip(w["nodes"], w["nodes"][1:]):
            meters += math.dist(points[p], points[q])
            if q not in corners:
                continue
            # Hacia arriba: la distancia recta entre la velocidad máxima nunca lo supera.
            row = (math.ceil(meters / speed * 10) / 10, avenue, tags.get("name", ""))
            pairs = {"yes": [(start, q)], "-1": [(q, start)]}.get(oneway, [(start, q), (q, start)])
            for a, b in pairs:
                if a != b and (b not in edges[a] or row[0] < edges[a][b][0]):
                    edges[a][b] = row
            start, meters = q, 0.0

    keep = sorted(largest_component(edges), key=lambda n: (points[n][1], points[n][0], n))
    index = {n: i for i, n in enumerate(keep)}
    positions = [points[n] for n in keep]
    streets, avenues, names = [], [], []
    for a in keep:
        for b, (seconds, avenue, name) in sorted(edges[a].items(), key=lambda kv: index.get(kv[0], -1)):
            if b not in index:
                continue
            streets.append([index[a], index[b], seconds])
            if avenue:
                avenues.append([index[a], index[b]])
            if name:
                names.append([index[a], index[b], name])

    places, seen = [], set()
    for e in elements:
        tags = e.get("tags", {})
        kind = KINDS.get(tags.get("amenity") or tags.get("leisure"))
        name = tags.get("name")
        if not kind or not name or (kind, name) in seen:
            continue
        spot = e if "lat" in e else e["center"]
        here = project(spot["lat"], spot["lon"])
        node = min(range(len(positions)), key=lambda i: math.dist(here, positions[i]))
        if math.dist(here, positions[node]) > 200:
            continue
        seen.add((kind, name))
        places.append([name, kind, node])

    json.dump({
        "name": "Pisco",
        "source": "© colaboradores de OpenStreetMap, ODbL",
        "positions": positions, "streets": streets, "blocked": [],
        "avenues": avenues, "names": names, "places": sorted(places, key=lambda p: (p[1], p[0])),
    }, open(target, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print(f"{len(positions)} esquinas, {len(streets)} tramos, {len(places)} lugares; "
          f"se descartaron {len(corners) - len(keep)} esquinas sin ida y vuelta")


if __name__ == "__main__":
    main(*sys.argv[1:])
