"""El mapa del Perú como grafo: qué departamentos comparten límite. El Callao va aparte."""

BORDERS = {
    "Tumbes": ["Piura"],
    "Piura": ["Lambayeque", "Cajamarca"],
    "Lambayeque": ["Cajamarca", "La Libertad"],
    "Cajamarca": ["La Libertad", "Amazonas"],
    "La Libertad": ["Amazonas", "San Martín", "Huánuco", "Áncash"],
    "Amazonas": ["San Martín", "Loreto"],
    "San Martín": ["Loreto", "Huánuco"],
    "Loreto": ["Huánuco", "Ucayali"],
    "Áncash": ["Huánuco", "Lima"],
    "Huánuco": ["Ucayali", "Pasco", "Lima"],
    "Ucayali": ["Pasco", "Junín", "Cusco", "Madre de Dios"],
    "Pasco": ["Junín", "Lima"],
    "Lima": ["Callao", "Junín", "Huancavelica", "Ica"],
    "Callao": [],
    "Junín": ["Huancavelica", "Ayacucho", "Cusco"],
    "Huancavelica": ["Ica", "Ayacucho"],
    "Ica": ["Ayacucho", "Arequipa"],
    "Ayacucho": ["Apurímac", "Arequipa", "Cusco"],
    "Apurímac": ["Arequipa", "Cusco"],
    "Cusco": ["Madre de Dios", "Arequipa", "Puno"],
    "Madre de Dios": ["Puno"],
    "Arequipa": ["Puno", "Moquegua"],
    "Puno": ["Moquegua", "Tacna"],
    "Moquegua": ["Tacna"],
    "Tacna": [],
}
EDGES = [(a, b) for a, row in BORDERS.items() for b in row]
NORTH = ["Piura", "San Martín", "Lambayeque", "Cajamarca", "La Libertad", "Amazonas", "Tumbes"]


def north_edges() -> list[tuple[str, str]]:
    return [(a, b) for a, b in EDGES if a in NORTH and b in NORTH]
