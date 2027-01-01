"""Backprop en una cadena de cinco nodos: a = u·x, h = tanh(a), o = v·h, p = sigmoide(o), L."""

import numpy as np


def forward(u: float, v: float, x: float, y: int) -> dict[str, float]:
    a = u * x
    h = np.tanh(a)
    o = v * h
    p = 1 / (1 + np.exp(-o))
    L = -np.log(p if y else 1 - p)
    return {"a": float(a), "h": float(h), "o": float(o), "p": float(p), "L": float(L)}


def backward(u: float, v: float, x: float, y: int) -> dict[str, float]:
    """Derivada de L respecto de cada nodo, de la salida hacia atrás."""
    n = forward(u, v, x, y)
    d = {"L": 1.0}
    d["p"] = (n["p"] - y) / (n["p"] * (1 - n["p"]))
    d["o"] = d["p"] * n["p"] * (1 - n["p"])
    d["v"] = d["o"] * n["h"]
    d["h"] = d["o"] * v
    d["a"] = d["h"] * (1 - n["h"] ** 2)
    d["u"] = d["a"] * x
    return d


U, V, INPUT, LABEL, ETA = 0.5, -1.0, 2.0, 1, 0.5


def main() -> None:
    n, d = forward(U, V, INPUT, LABEL), backward(U, V, INPUT, LABEL)
    print("Hacia adelante:", "  ".join(f"{k} = {x:.4f}" for k, x in n.items()))
    print("Hacia atrás:   ", "  ".join(f"d{k} = {x:.4f}" for k, x in d.items()))
    step = 1e-5
    by_hand = (forward(U + step, V, INPUT, LABEL)["L"] - forward(U - step, V, INPUT, LABEL)["L"]) / (2 * step)
    print(f"du con diferencias finitas: {by_hand:.4f}")
    u, v = U - ETA * d["u"], V - ETA * d["v"]
    print(f"Un paso con eta = {ETA}: u = {u:.4f}, v = {v:.4f}, pérdida {forward(u, v, INPUT, LABEL)['L']:.4f}")


if __name__ == "__main__":
    main()
