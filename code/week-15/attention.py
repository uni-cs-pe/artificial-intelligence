"""Atención con una cabeza y máscara: cada token mezcla lo que hay hasta él."""

import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, causal: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Devuelve (mezclas, pesos). Una fila por token."""
    scores = Q @ K.T / np.sqrt(K.shape[1])
    if causal:
        scores = np.where(np.tri(len(Q), dtype=bool), scores, -np.inf)
    weights = softmax(scores)
    return weights @ V, weights


TOKENS = ["hospital", "volvió", "al"]
Q = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 0.0]])
K = np.array([[2.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
V = np.array([[4.0, 0.0], [0.0, 2.0], [1.0, 1.0]])


def spread(d: int, rng: np.random.Generator, trials: int = 2000) -> tuple[float, float, float]:
    """Vectores al azar de d números: desviación del producto y mayor peso entre 10 claves, sin y con escala."""
    q, keys = rng.normal(size=(trials, d)), rng.normal(size=(trials, 10, d))
    scores = np.einsum("nd,nkd->nk", q, keys)
    return float(scores.std()), float(softmax(scores).max(axis=1).mean()), float(softmax(scores / np.sqrt(d)).max(axis=1).mean())


def main() -> None:
    np.set_printoptions(precision=3, suppress=True)
    print("Q K^T\n", Q @ K.T)
    for causal in (False, True):
        out, weights = attention(Q, K, V, causal)
        print("Pesos", "con máscara" if causal else "sin máscara", "\n", weights)
    print("Mezclas con máscara\n", out)
    print(f"{'d':>5} {'desviación':>11} {'mayor peso':>11} {'mayor peso, dividiendo':>23}")
    rng = np.random.default_rng(15)
    for d in (4, 64, 512):
        a, b, c = spread(d, rng)
        print(f"{d:5} {a:11.2f} {b:11.2f} {c:23.2f}")


if __name__ == "__main__":
    main()
