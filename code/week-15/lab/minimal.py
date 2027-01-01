"""Laboratorio de la semana 15: un modelo de lenguaje mínimo y un verificador.

Completen las siete funciones con NotImplementedError y corran `make test`.
Con todas listas, `make lab` entrena, escribe nombres y revisa rutas.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np

from attention import attention
from mundo import City
from ngram import END, Bigram, perplexity

NAMES = [n for n in (Path(__file__).parent / "distritos.txt").read_text(encoding="utf-8").splitlines() if not n.startswith("#")]


def spell(name: str) -> list[str]:
    """Un nombre como lista de caracteres, con el símbolo de fin."""
    return [*name, END]


def split_names(names: list[str], rng: np.random.Generator) -> tuple[list[str], list[str], list[str]]:
    """Entrenamiento, validación y prueba: 60 %, 20 % y 20 % de los nombres, al azar.

    Hay distritos que se llaman igual. ¿Qué hay que hacer antes de separar?
    """
    raise NotImplementedError


def mixed(bigram: Bigram, weight: float) -> np.ndarray:
    """La matriz weight * P(b | a) + (1 - weight) * P(b).

    P(b) es la frecuencia del carácter b sin mirar el anterior. Sale de
    bigram.counts, y cada fila del resultado suma 1.
    """
    raise NotImplementedError


def measure(bigram: Bigram, P: np.ndarray, names: list[str]) -> float:
    """Perplejidad de los nombres con la matriz P, contando el inicio y el fin de cada uno."""
    raise NotImplementedError


def choose_weight(bigram: Bigram, valid: list[str], weights: list[float]) -> float:
    """El peso con menor perplejidad en validación."""
    raise NotImplementedError


def multi_head(X: np.ndarray, Q: np.ndarray, K: np.ndarray, V: np.ndarray, O: np.ndarray, heads: int) -> np.ndarray:
    """Atención con varias cabezas y máscara.

    X @ Q se parte por columnas en `heads` pedazos iguales, y lo mismo con K y V.
    Cada cabeza aplica attention a los suyos. Los resultados se ponen uno al
    lado del otro y se multiplican por O.
    """
    raise NotImplementedError


def looks_ahead(layer: Callable[[np.ndarray], np.ndarray], X: np.ndarray) -> bool:
    """¿Alguna fila de layer(X) cambia cuando se modifican solo las filas posteriores de X?

    `layer` es una función cualquiera: no se puede mirar su código, solo probarla.
    """
    raise NotImplementedError


def verify_route(city: City, start: int, goal: int, route: list[int], seconds: float) -> list[str]:
    """Los motivos para rechazar la ruta. Lista vacía: se acepta.

    Revisen que no esté vacía, que empiece y termine donde debe, que las
    esquinas existan, que haya calle abierta entre cada par y que el tiempo
    declarado difiera del real en 1 segundo como máximo. No debe lanzar
    excepciones: el que propone la ruta puede inventar cualquier cosa.
    """
    raise NotImplementedError
