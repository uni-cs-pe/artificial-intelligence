"""P0: qué zonas de la ciudad quedaron aisladas."""

from collections.abc import Iterable

from mundo import City, Place


def reachable(city: City, start: int) -> set[int]:
    """Las esquinas a las que se llega desde `start`, incluida `start`."""
    raise NotImplementedError


def served(city: City, base: int) -> set[int]:
    """Las esquinas a las que se puede ir desde `base` y volver."""
    raise NotImplementedError


def isolated(city: City, bases: Iterable[int]) -> set[int]:
    """Las esquinas que ninguna base atiende."""
    raise NotImplementedError


def zones(city: City, corners: Iterable[int]) -> list[set[int]]:
    """Agrupa `corners` en zonas conectadas, sin importar el sentido de las calles."""
    raise NotImplementedError


def cut_off_places(city: City, bases: Iterable[int]) -> list[Place]:
    """Los lugares que quedaron en esquinas aisladas, por tipo y nombre."""
    raise NotImplementedError
