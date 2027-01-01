"""Las emergencias y las brigadas que las atienden."""

from dataclasses import dataclass

import numpy as np

from .city import City

SKILLS = ("médica", "rescate", "bomberos")


@dataclass(frozen=True)
class Incident:
    """Una emergencia: dónde es, qué pide, cuánto dura y hasta cuándo sirve llegar."""

    id: int
    node: int
    skill: str
    people: int
    service: float
    deadline: float


@dataclass(frozen=True)
class Brigade:
    """Una brigada: dónde espera y qué tipos de emergencia sabe atender."""

    id: int
    base: int
    skills: frozenset[str]


@dataclass(frozen=True)
class Scenario:
    city: City
    incidents: tuple[Incident, ...]
    brigades: tuple[Brigade, ...]


def generate_scenario(city: City, seed: int, incidents: int = 8, brigades: int = 3) -> Scenario:
    """Reparte emergencias y brigadas en esquinas distintas.

    Si la ciudad tiene lugares conocidos, las brigadas esperan en bomberos,
    hospitales, centros de salud y comisarías; si no alcanzan, donde toque.

    Entre todas las brigadas siempre se cubren los tres tipos, pero nada
    garantiza que se llegue a tiempo a todo: eso lo decide el plan.
    """
    if incidents + brigades > len(city):
        raise ValueError("no hay esquinas para tantas emergencias y brigadas")
    if brigades < 1:
        raise ValueError("hace falta al menos una brigada")
    rng = np.random.default_rng(seed)
    known = sorted({p.node for p in city.places_of("bomberos", "hospital", "centro de salud", "comisaría")})
    bases = [int(n) for n in rng.permutation(known)][:brigades]
    rest = [int(n) for n in rng.permutation(len(city)) if int(n) not in bases]
    nodes = bases + rest[:incidents + brigades - len(bases)]
    team = []
    for i in range(brigades):
        skills = {s for k, s in enumerate(SKILLS) if k % brigades == i}
        skills.add(SKILLS[int(rng.integers(len(SKILLS)))])
        team.append(Brigade(i, nodes[i], frozenset(skills)))
    calls = []
    for i in range(incidents):
        calls.append(Incident(
            id=i,
            node=nodes[brigades + i],
            skill=SKILLS[int(rng.integers(len(SKILLS)))],
            people=int(rng.integers(1, 9)),
            service=float(rng.integers(3, 13) * 60),
            deadline=float(rng.integers(15, 61) * 60),
        ))
    return Scenario(city, tuple(calls), tuple(team))
