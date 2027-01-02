"""Un precio para cada error: el umbral que menos cuesta, y una neurona que corrige la puntuación."""

import numpy as np

from neuron import fit, log_loss, sigmoid
from rare import calls, confusion

GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)


def cost(score, y, threshold: float, miss: float) -> float:
    """Falsas alarmas más `miss` por cada grave que se pierde."""
    _, fp, fn, _ = confusion(score >= threshold, y)
    return fp + miss * fn


def cheapest(score, y, miss: float) -> float:
    return float(GRID[np.argmin([cost(score, y, t, miss) for t in GRID])])


def logit(score: np.ndarray) -> np.ndarray:
    return np.log(score / (1 - score))


def main() -> None:
    (score, y), (fresh, truth) = calls(10000, np.random.default_rng(14)), calls(10000, np.random.default_rng(15))
    near = (score > 0.45) & (score < 0.55)
    print(f"De las llamadas con puntuación entre 0.45 y 0.55, eran graves {y[near].sum()} de {near.sum()}: {y[near].mean():.3f}")
    w, b, _ = fit(logit(score)[:, None], y, 0.3, 5000)
    fixed, fresh_fixed = sigmoid(logit(score) * w[0] + b), sigmoid(logit(fresh) * w[0] + b)
    near = (fixed > 0.45) & (fixed < 0.55)
    print(f"Una neurona encima: w = {w[0]:.2f}, b = {b:.2f}. Entre 0.45 y 0.55 eran graves {y[near].sum()} de {near.sum()}: {y[near].mean():.3f}")
    print(f"Pérdida en datos nuevos: puntuación {log_loss(fresh, truth):.3f}, corregida {log_loss(fresh_fixed, truth):.3f}, decir siempre {y.mean():.4f}: {log_loss(np.full(len(truth), y.mean()), truth):.3f}")
    print("Costo en datos nuevos, en falsas alarmas")
    print("perder una cuesta  umbral elegido  costo   con 0.5  fórmula sobre la puntuación  fórmula, corregida")
    for miss in (5, 50, 500):
        t, rule = cheapest(score, y, miss), 1 / (1 + miss)
        print(f"{miss:17} {t:15.2f} {cost(fresh, truth, t, miss):6.0f} {cost(fresh, truth, 0.5, miss):9.0f} {cost(fresh, truth, rule, miss):28.0f} {cost(fresh_fixed, truth, rule, miss):19.0f}")


if __name__ == "__main__":
    main()
