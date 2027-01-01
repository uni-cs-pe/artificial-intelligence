"""El reconocimiento de Pisco: python report.py [semilla]"""

import sys
from collections import Counter

from mundo import load_pisco, shake
from mundo.draw import draw_city
from yanapay.recon import cut_off_places, isolated, zones

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 56
city = shake(load_pisco(), seed)
bases = sorted({p.node for p in city.places_of("bomberos", "hospital")})

alone = isolated(city, bases)
groups = zones(city, alone)
print(f"Sismo simulado {seed}: {len(city.blocked)} calles bloqueadas")
print(f"Esquinas aisladas: {len(alone)} de {len(city)}, en {len(groups)} zonas")
print("Las zonas más grandes:", [len(g) for g in groups[:5]])
places = cut_off_places(city, bases)
print("Lugares aislados:", dict(Counter(p.kind for p in places)))
for p in places:
    if p.kind != "colegio":
        print(f"  {p.kind}: {p.name}")
draw_city(city, "mapa.png", marks={"aisladas": alone, "bases": bases}, title=f"Pisco, sismo simulado {seed}")
