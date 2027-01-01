"""Escribe los datos de las figuras de la semana en figures/week-14/data/."""

import json
from pathlib import Path

import numpy as np

from graph import ETA, INPUT, LABEL, U, V, backward, forward
from network import accuracy, new_net, predict, train
from neuron import fit, sigmoid
from overfit import experiment
from rare import calls, confusion, rates
from soil import buildings

OUT = Path(__file__).parents[2] / "figures" / "week-14" / "data"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(14)
    (X, y), (Xt, yt) = buildings(200, rng), buildings(1000, rng)
    w, b, _ = fit(X, y, 0.5, 2000)
    net = train(new_net(2, 8, np.random.default_rng(0)), X, y, 0.5, 4000)[0]
    axis = np.linspace(-1, 1, 61)
    cells = np.array([[u, v] for v in axis for u in axis])
    regions = {"line": (sigmoid(cells @ w + b) >= 0.5).astype(int).reshape(61, 61).tolist(),
               "net": (predict(net, cells) >= 0.5).astype(int).reshape(61, 61).tolist()}
    scores = {"line": accuracy(sigmoid(Xt @ w + b), yt), "net": accuracy(predict(net, Xt), yt)}

    _, _, train_loss, valid_loss, _, _ = experiment(0)
    epochs = sorted({int(round(e)) for e in np.geomspace(1, 5000, 120)})
    score, grave = calls(10000, np.random.default_rng(14))
    thresholds = np.round(np.arange(0.02, 0.98, 0.02), 2)
    pr = [rates(*confusion(score >= t, grave)) for t in thresholds]
    data = {
        "axis": axis.round(4).tolist(), "points": X.round(3).tolist(), "labels": y.tolist(), "regions": regions, "scores": scores,
        "graph": {"u": U, "v": V, "x": INPUT, "y": LABEL, "eta": ETA, "forward": forward(U, V, INPUT, LABEL), "backward": backward(U, V, INPUT, LABEL)},
        "epochs": epochs, "train": [train_loss[e] for e in epochs], "valid": [valid_loss[e] for e in epochs], "best": int(np.argmin(valid_loss)),
        "thresholds": thresholds.tolist(), "accuracy": [a for a, _, _ in pr], "precision": [p for _, p, _ in pr], "recall": [r for _, _, r in pr],
    }
    (OUT / "learning.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
