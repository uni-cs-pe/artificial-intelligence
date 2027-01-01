"""Dibuja una ciudad con matplotlib. Hay que importarlo aparte: from mundo.draw import draw_city."""

from collections.abc import Iterable

import matplotlib

matplotlib.use("agg")  # escribe archivos; el contenedor no tiene pantalla
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

from .city import City


def draw_city(city: City, path, *, route: Iterable[int] = (), marks: dict[str, Iterable[int]] | None = None,
              title: str = "") -> None:
    """Guarda en `path` un mapa con las calles abiertas, las bloqueadas, una ruta y esquinas marcadas.

    `marks` asocia un nombre para la leyenda con sus esquinas: {"aisladas": [4, 8]}.
    """
    p = city.positions
    fig, ax = plt.subplots(figsize=(9, 9), layout="constrained")
    opened = [(p[a], p[b]) for a, row in enumerate(city.streets) for b in row]
    ax.add_collection(LineCollection(opened, colors="#b8b2ae", linewidths=0.9))
    ax.add_collection(LineCollection([(p[a], p[b]) for a, b in city.blocked], colors="#800000", linewidths=1.0))
    route = list(route)
    if route:
        ax.plot(*zip(*(p[n] for n in route)), color="#2f6f6a", linewidth=3.5)
    for (label, nodes), color in zip((marks or {}).items(), ("#c99a2e", "#3d5a8c", "#2f6f6a", "#1f1d22")):
        nodes = list(nodes)
        if nodes:
            ax.scatter(*zip(*(p[n] for n in nodes)), s=26, color=color, label=label, zorder=3)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set(title=title or city.name, xlabel="metros al este", ylabel="metros al norte")
    if marks:
        ax.legend(loc="upper right")
    if city.places:
        ax.text(0, 0, "© colaboradores de OpenStreetMap", transform=ax.transAxes, fontsize=8, va="bottom")
    fig.savefig(path, dpi=110)
    plt.close(fig)
