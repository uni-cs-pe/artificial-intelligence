"""Qué aporta cada pieza del bloque: quitarla, medir y mirar cómo aprende."""

import numpy as np

from ngram import END, perplexity
from reports import INDEX, PLACES, VOCABULARY, encode, generate, keeps_the_rule, trained, transformer_probabilities
from transformer import Params, loss_and_gradients, new_params
from vectors import cosine

# Sin values, la atención entrega ceros; sin W2, la red entrega ceros. Lo demás no cambia.
VARIANTS = {"completo": None, "sin atención": "V", "sin red": "W2"}


def train_without(piece: str | None, steps: int = 600, every: int = 25, seed: int = 15) -> tuple[Params, list[tuple[int, float]]]:
    """Entrena con una matriz fija en cero. Devuelve también la perplejidad después de «al» cada tantos pasos."""
    _, _, _, train_set, test_set = trained()
    after_al = np.concatenate([[a == "al" for a in [END, *s[:-1]]] for s in test_set])
    rng = np.random.default_rng(seed)
    p = new_params(len(VOCABULARY), 20, 24, rng)
    if piece:
        p[piece][:] = 0
    ids, targets, use = encode(train_set)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    s = {k: np.zeros_like(v) for k, v in p.items()}
    curve = [(0, perplexity(transformer_probabilities(p, test_set)[after_al]))]
    for t in range(1, steps + 1):
        part = rng.integers(len(ids), size=32)
        g = loss_and_gradients(p, ids[part], targets[part], use[part])[1]
        for k in p:
            if k == piece:
                continue
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            s[k] = 0.999 * s[k] + 0.001 * g[k] ** 2
            p[k] -= 0.01 * (m[k] / (1 - 0.9**t)) / (np.sqrt(s[k] / (1 - 0.999**t)) + 1e-8)
        if t % every == 0:
            curve.append((t, perplexity(transformer_probabilities(p, test_set)[after_al])))
    return p, curve


def through_layers(layers: int, residual: bool, seed: int = 15, d: int = 24, trials: int = 200) -> tuple[float, float]:
    """Capas h = tanh(x W) al azar. Cuánto cambia de tamaño el vector al subir, y el gradiente al bajar (mediana)."""
    rng = np.random.default_rng([seed, layers])  # las mismas matrices con residual y sin él
    up, down = [], []
    for _ in range(trials):
        x = start = rng.normal(size=d)
        slopes = []
        for _ in range(layers):
            W = rng.normal(size=(d, d)) / np.sqrt(d)
            h = np.tanh(x @ W)
            slopes.append(W * (1 - h**2))
            x = x + h if residual else h
        g = first = rng.normal(size=d)
        for slope in reversed(slopes):
            g = g + slope @ g if residual else slope @ g
        up.append(np.linalg.norm(x) / np.linalg.norm(start))
        down.append(np.linalg.norm(g) / np.linalg.norm(first))
    return float(np.median(up)), float(np.median(down))


def main() -> None:
    _, params, _, _, test_set = trained()
    print("Parámetros:", "  ".join(f"{k} {v.shape[0]}x{v.shape[1]}" for k, v in params.items()))
    E = params["E"]
    places = [cosine(E[INDEX[a]], E[INDEX[b]]) for i, a in enumerate(PLACES) for b in PLACES[:i]]
    print(f"Coseno de los embeddings aprendidos: hoy y noche {cosine(E[INDEX['hoy']], E[INDEX['noche']]):.2f}; "
          f"dos lugares, {min(places):.2f} a {max(places):.2f}")
    print(f"{'':14}{'perplejidad':>12}{'después de «al»':>17}{'cumplen la regla':>18}")
    for name, piece in VARIANTS.items():
        p, curve = train_without(piece)
        rng = np.random.default_rng(1)
        good = np.mean([keeps_the_rule(generate(p, rng)) for _ in range(300)])
        print(f"{name:14}{perplexity(transformer_probabilities(p, test_set)):12.2f}{curve[-1][1]:17.2f}{100 * good:17.0f}%")
        print("    después de «al», por paso:", "  ".join(f"{t}: {v:.2f}" for t, v in curve if t in (0, 50, 100, 200, 300)))
    print("capas   gradiente que llega abajo     tamaño del vector arriba")
    print("        sin residual  con residual    sin residual  con residual")
    for layers in (1, 4, 16, 64):
        (up, down), (up_r, down_r) = through_layers(layers, False), through_layers(layers, True)
        print(f"{layers:5}{down:15.3f}{down_r:14.2f}{up:16.3f}{up_r:14.2f}")


if __name__ == "__main__":
    main()
