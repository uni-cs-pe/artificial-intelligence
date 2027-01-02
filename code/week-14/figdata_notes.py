"""Escribe los datos de las figuras que amplían los apuntes en figures/week-14/data/notes.json."""

import json
from pathlib import Path

import numpy as np

import band
import branch
import capacity
import memory
import neuron
import onestep
from costs import GRID, cheapest, cost
from filters import EDGE, MOVED, WALL, slide
from network import accuracy, new_net, predict, train
from rare import calls
from soil import buildings
from triangle import net as triangle

OUT = Path(__file__).parents[2] / "figures" / "week-14" / "data" / "notes.json"


def regions(net, axis, other=None) -> list[list[int]]:
    """La decisión de la red en una grilla: una fila por cada valor de la segunda feature."""
    other = axis if other is None else other
    cells = np.array([[u, v] for v in other for u in axis])
    return (predict(net, cells) >= 0.5).astype(int).reshape(len(other), len(axis)).tolist()


def town() -> list[dict]:
    """La recta de los cuatro barrios después de cada cantidad de pasos."""
    out = []
    for steps in (0, 1, 2, 3, 10, 100, 1000):
        w, b, _ = neuron.fit(neuron.X, neuron.Y, 0.5, steps)
        p = neuron.sigmoid(neuron.X @ w + b)
        out.append({"steps": steps, "w": w.tolist(), "b": float(b), "p": p.tolist(), "loss": neuron.log_loss(p, neuron.Y)})
    return out


def main() -> None:
    axis = np.linspace(-1, 1, 51)
    data = {"axis": axis.round(4).tolist(), "town": town()}

    ws = np.linspace(-0.6, 3.2, 120)
    data["step"] = {"w": ws.round(4).tolist(), "loss": [onestep.loss(w) for w in ws], "best": onestep.best(),
                    "paths": [{"eta": eta, "w": (p := onestep.path(eta, 6)), "loss": [onestep.loss(w) for w in p]} for eta in (0.05, 0.5, 4.0)]}

    rng = np.random.default_rng(14)
    (X, y), (Xt, yt) = buildings(200, rng), buildings(1000, rng)
    data["lines"] = {"points": X.round(3).tolist(), "labels": y.tolist(), "maps": []}
    w, b, _ = neuron.fit(X, y, 0.5, 2000)
    cells = np.array([[u, v] for v in axis for u in axis])
    data["lines"]["maps"].append({"map": (neuron.sigmoid(cells @ w + b) >= 0.5).astype(int).reshape(51, 51).tolist(),
                                  "score": accuracy(neuron.sigmoid(Xt @ w + b), yt)})
    for hidden, seed in ((1, 0), (2, 2)):  # con 2, la semilla 2 llega a la menor pérdida
        net = train(new_net(2, hidden, np.random.default_rng(seed)), X, y, 0.5, 4000)[0]
        data["lines"]["maps"].append({"map": regions(net, axis), "score": accuracy(predict(net, Xt), yt)})

    xs = np.linspace(0, 8, 81)
    data["band"] = {"x": xs.tolist(), "layers": [band.layers(x) for x in xs], "marks": [[x, *band.layers(x)] for x in band.PRESSURES]}
    data["branch"] = {"forward": branch.forward(branch.U), "backward": branch.backward(branch.U)}

    (A, a), wrong, (At, at), nets = memory.snapshots()
    data["memory"] = {"points": A.round(3).tolist(), "labels": a.tolist(), "wrong": wrong.tolist(),
                      "maps": [{"epoch": e, "map": regions(n, axis), "train": int(((predict(n, A) >= 0.5) == a).sum()),
                                "wrong": int(((predict(n, A) >= 0.5) == a)[wrong].sum()), "test": accuracy(predict(n, At), at)}
                               for e, n in zip(memory.EPOCHS, nets)]}

    rows = capacity.curves(0)[0]
    data["capacity"] = {"sizes": capacity.SIZES, "train": rows[:, 0].tolist(), "valid": rows[:, 1].tolist()}

    score, grave = calls(10000, np.random.default_rng(14))
    data["costs"] = {"t": GRID.tolist(), "rows": [{"miss": m, "cost": [cost(score, grave, t, m) for t in GRID], "best": cheapest(score, grave, m)} for m in (5, 50, 500)]}
    data["filter"] = {"edge": EDGE.tolist(), "wall": WALL.tolist(), "moved": MOVED.tolist(), "out": slide(WALL, EDGE).tolist(), "outMoved": slide(MOVED, EDGE).tolist()}
    wide = np.linspace(-1.5, 5.5, 71)
    data["triangle"] = {"axis": wide.round(3).tolist(), "map": regions(triangle(3), wide)}
    OUT.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
