"""Un mapa mal pintado que se repara cambiando un departamento por vez.

Los movimientos se eligieron a mano. El programa comprueba que cada uno respete la
regla: el departamento está en conflicto y recibe un color con el menor número de choques.
"""

COLORS = {"r": "rojo", "v": "verde", "a": "azul"}
EDGES = [("Tumbes", "Piura"), ("Piura", "Lambayeque"), ("Piura", "Cajamarca"), ("Lambayeque", "Cajamarca"),
         ("Lambayeque", "La Libertad"), ("Cajamarca", "La Libertad"), ("Cajamarca", "Amazonas"),
         ("La Libertad", "Amazonas"), ("La Libertad", "San Martín"), ("Amazonas", "San Martín")]
START = {"Tumbes": "a", "Piura": "r", "Lambayeque": "v", "Cajamarca": "v", "La Libertad": "r", "Amazonas": "r",
         "San Martín": "r"}
MOVES = [("San Martín", "v"), ("Cajamarca", "a"), ("Amazonas", "a"), ("Cajamarca", "v"), ("Lambayeque", "a")]


def clashes(colors: dict) -> list[tuple[str, str]]:
    return [(x, y) for x, y in EDGES if colors[x] == colors[y]]


def count(colors: dict, x: str) -> dict[str, int]:
    """Con cuántas vecinas chocaría x con cada color."""
    around = [b if a == x else a for a, b in EDGES if x in (a, b)]
    return {c: sum(colors[y] == c for y in around) for c in COLORS}


def steps() -> list[dict]:
    colors, out = dict(START), [{"colors": dict(START), "clashes": clashes(START)}]
    for x, new in MOVES:
        options = count(colors, x)
        assert options[colors[x]] > 0 and options[new] == min(options.values())
        colors[x] = new
        out.append({"colors": dict(colors), "clashes": clashes(colors), "x": x, "new": new, "options": options})
    return out


if __name__ == "__main__":
    for s in steps():
        if "x" in s:
            print(f"{s['x']:11} choques con cada color {s['options']}  pasa a {COLORS[s['new']]:6}", end="")
        else:
            print(f"{'inicio':63}", end="")
        print(f" quedan {len(s['clashes'])}:", ", ".join("–".join(c) for c in s["clashes"]) or "ninguno")
