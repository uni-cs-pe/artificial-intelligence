"""P5: el agente completo, y cómo saber si sirve y a quién deja de lado."""

from collections.abc import Callable, Iterable, Sequence

import numpy as np

from evaluation import Outcome, Response, Stop
from mundo import Incident, Scenario
from yanapay.dispatch import improve, points
from yanapay.routes import astar, time_matrix


def respond(scenario: Scenario, seed: int) -> Response:
    """Decide qué brigada va a cada emergencia, en qué orden y por qué calles."""
    raise NotImplementedError


def why_not(scenario: Scenario, outcome: Outcome, incident: int) -> str:
    """Por qué no se atendió una emergencia. Una de estas palabras, en este orden de revisión:

    "atendida"   sí se atendió
    "aislada"    ninguna brigada tiene ruta desde su base
    "habilidad"  las que tienen ruta no saben atenderla
    "plazo"      las que saben llegarían tarde aunque fueran directo desde su base
    "prioridad"  alguna podía ir, y el plan prefirió otras
    """
    raise NotImplementedError


def share_by_group(days: Iterable[tuple[Scenario, Outcome]], group_of: Callable[[Scenario, Incident], str]) -> dict[str, float]:
    """Qué parte de las personas de cada grupo recibió ayuda, juntando todos los días."""
    raise NotImplementedError


def mean_interval(differences: Sequence[float], seed: int, level: float = 0.95, samples: int = 2000) -> tuple[float, float]:
    """Un intervalo para el promedio de `differences`, por bootstrap: remuestrear con reemplazo.

    Los extremos son los percentiles que dejan (1 - level) / 2 a cada lado.
    """
    raise NotImplementedError
