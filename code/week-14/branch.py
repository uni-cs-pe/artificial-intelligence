"""Backprop cuando un nodo alimenta a dos: las derivadas que le llegan se suman."""

from neuron import sigmoid
import numpy as np

X, U, A1, A2, V1, V2 = 1.0, 2.0, 0.5, 1.5, 2.0, -1.0


def relu(z: float) -> float:
    return max(0.0, z)


def forward(u: float) -> dict[str, float]:
    """h = relu(u x); g1 = relu(a1 h); g2 = relu(a2 h); o = v1 g1 + v2 g2; respuesta correcta, 1."""
    h = relu(u * X)
    g1, g2 = relu(A1 * h), relu(A2 * h)
    o = V1 * g1 + V2 * g2
    p = float(sigmoid(o))
    return {"h": h, "g1": g1, "g2": g2, "o": o, "p": p, "L": float(-np.log(p))}


def backward(u: float) -> dict[str, float]:
    n = forward(u)
    d = {"o": n["p"] - 1}
    d["g1"], d["g2"] = d["o"] * V1, d["o"] * V2
    d["via1"] = d["g1"] * (n["g1"] > 0) * A1
    d["via2"] = d["g2"] * (n["g2"] > 0) * A2
    d["h"] = d["via1"] + d["via2"]
    d["u"] = d["h"] * (n["h"] > 0) * X
    return d


def main() -> None:
    print("Hacia adelante:", "  ".join(f"{k} = {v:.4f}" for k, v in forward(U).items()))
    d = backward(U)
    print("Hacia atrás:   ", "  ".join(f"d{k} = {d[k]:.4f}" for k in ("o", "g1", "g2")))
    print(f"A h le llega:    {d['via1']:.4f} por g1  y  {d['via2']:.4f} por g2;  dh = {d['h']:.4f}  du = {d['u']:.4f}")
    step = 1e-5
    print(f"du con diferencias finitas: {(forward(U + step)['L'] - forward(U - step)['L']) / (2 * step):.4f}")


if __name__ == "__main__":
    main()
