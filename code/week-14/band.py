"""Una red 1-2-1 escrita a mano: la válvula se abre si la presión está entre 2 y 6."""

import numpy as np

from network import Net
from neuron import sigmoid

NET = Net(np.array([[2.0, 2.0]]), np.array([-4.0, -12.0]), np.array([3.0, -3.0]), -3.0)
PRESSURES = (1.0, 4.0, 7.0)


def layers(x: float) -> tuple[float, float, float, float]:
    """(h1, h2, o, p) para una presión."""
    h = np.tanh(np.array([x]) @ NET.W + NET.c)
    o = float(h @ NET.v + NET.b)
    return float(h[0]), float(h[1]), o, float(sigmoid(o))


if __name__ == "__main__":
    print("presión      h1      h2       o       p")
    for x in (*PRESSURES, 2.0, 6.0):
        print(f"{x:7.1f}" + "".join(f"{v:8.3f}" for v in layers(x)))
