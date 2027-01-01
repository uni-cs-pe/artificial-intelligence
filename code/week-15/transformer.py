"""Un transformer diminuto: un bloque, una cabeza, y su gradiente escrito a mano.

Cada token recibe un vector (embedding más posición). El bloque hace dos cosas y
suma cada resultado a lo que ya había: mezclar con los anteriores (atención) y
transformar cada posición por separado (una red de una capa oculta). Le falta la
normalización que usan los modelos grandes: con un solo bloque no hizo falta.
"""

import numpy as np

from attention import softmax

type Params = dict[str, np.ndarray]


def new_params(vocabulary: int, length: int, d: int, rng: np.random.Generator) -> Params:
    shapes = {"E": (vocabulary, d), "Pos": (length, d), "Q": (d, d), "K": (d, d), "V": (d, d),
              "W1": (d, 2 * d), "W2": (2 * d, d), "U": (d, vocabulary)}
    return {name: rng.normal(size=shape) / np.sqrt(shape[0] if name not in ("E", "Pos") else d) for name, shape in shapes.items()}


def forward(p: Params, ids: np.ndarray) -> tuple[np.ndarray, dict]:
    """ids: oraciones x tokens. Devuelve las probabilidades del siguiente token y lo intermedio."""
    n = ids.shape[1]
    X = p["E"][ids] + p["Pos"][:n]
    q, key, v = X @ p["Q"], X @ p["K"], X @ p["V"]
    scores = q @ key.transpose(0, 2, 1) / np.sqrt(q.shape[2])
    A = softmax(np.where(np.tri(n, dtype=bool), scores, -np.inf))
    Y = X + A @ v                                   # residual: se suma a lo que había
    H = np.tanh(Y @ p["W1"])
    Z = Y + H @ p["W2"]
    return softmax(Z @ p["U"]), {"X": X, "q": q, "k": key, "v": v, "A": A, "Y": Y, "H": H, "Z": Z}


def loss_and_gradients(p: Params, ids: np.ndarray, targets: np.ndarray, use: np.ndarray) -> tuple[float, Params]:
    """La pérdida promedio en las posiciones donde `use` vale 1, y backprop."""
    P, c = forward(p, ids)
    rows, cols = np.indices(ids.shape)
    n, d = use.sum(), c["q"].shape[2]
    loss = -(np.log(np.maximum(P[rows, cols, targets], 1e-300)) * use).sum() / n
    dOut = P.copy()
    dOut[rows, cols, targets] -= 1
    dOut *= use[:, :, None] / n

    def outer(a, b):  # suma sobre oraciones y posiciones
        return np.einsum("bti,btj->ij", a, b)

    dZ = dOut @ p["U"].T
    dH = dZ @ p["W2"].T * (1 - c["H"] ** 2)
    dY = dZ + dH @ p["W1"].T
    dA = dY @ c["v"].transpose(0, 2, 1)
    dS = c["A"] * (dA - (dA * c["A"]).sum(axis=2, keepdims=True)) / np.sqrt(d)
    dq, dk, dv = dS @ c["k"], dS.transpose(0, 2, 1) @ c["q"], c["A"].transpose(0, 2, 1) @ dY
    dX = dY + dq @ p["Q"].T + dk @ p["K"].T + dv @ p["V"].T
    g = {"Q": outer(c["X"], dq), "K": outer(c["X"], dk), "V": outer(c["X"], dv), "W1": outer(c["Y"], dH),
         "W2": outer(c["H"], dZ), "U": outer(c["Z"], dOut), "E": np.zeros_like(p["E"]), "Pos": np.zeros_like(p["Pos"])}
    np.add.at(g["E"], ids, dX)
    g["Pos"][:ids.shape[1]] = dX.sum(axis=0)
    return float(loss), g


def train(p: Params, ids, targets, use, steps: int, rng: np.random.Generator, batch: int = 32, eta: float = 0.01) -> list[float]:
    """Adam: descenso de gradiente con el paso de cada peso ajustado por su historia. Cambia p."""
    m = {k: np.zeros_like(v) for k, v in p.items()}
    s = {k: np.zeros_like(v) for k, v in p.items()}
    losses = []
    for t in range(1, steps + 1):
        part = rng.integers(len(ids), size=batch)
        loss, g = loss_and_gradients(p, ids[part], targets[part], use[part])
        losses.append(loss)
        for k in p:
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            s[k] = 0.999 * s[k] + 0.001 * g[k] ** 2
            p[k] -= eta * (m[k] / (1 - 0.9**t)) / (np.sqrt(s[k] / (1 - 0.999**t)) + 1e-8)
    return losses
