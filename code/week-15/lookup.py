"""La atención como una búsqueda: una consulta, dos consultas a la vez, y el orden."""

import numpy as np

from attention import attention, softmax

# Cuatro palabras de «la brigada salió del hospital con agua hoy y volvió al …».
# Las keys están escritas a mano para poder leerlas: lugar, quién, carga, hora.
WORDS = ["brigada", "hospital", "agua", "hoy"]
KEYS = np.array([[0.0, 2, 0, 0], [2, 0, 0, 0], [0, 0, 2, 0], [0, 0, 0, 2]])
VALUES = np.array([[1.0, 1], [5, 0], [0, 5], [-5, 0]])
PLACE = np.array([3.0, 0, 1, 0])  # «al» busca sobre todo un lugar
TIME = np.array([0.0, 1, 0, 3])   # otra consulta del mismo token: busca una hora

VOCABULARY = ["del", "hospital", "al", "colegio", "."]


def ask(q: np.ndarray, keys: np.ndarray, values: np.ndarray) -> dict[str, np.ndarray]:
    """Los cuatro pasos de una consulta, por separado."""
    products = keys @ q
    scaled = products / np.sqrt(len(q))
    weights = softmax(scaled)
    return {"products": products, "scaled": scaled, "exp": np.exp(scaled), "weights": weights, "mix": weights @ values}


def last_mix(sentence: list[str], E: np.ndarray, position: np.ndarray | None) -> np.ndarray:
    """Lo que recibe el último token, con o sin vector de posición."""
    X = E[[VOCABULARY.index(w) for w in sentence]]
    if position is not None:
        X = X + position[:len(sentence)]
    return attention(X, X, X)[0][-1]


def main() -> None:
    np.set_printoptions(precision=3, suppress=True)
    for name, q in (("un lugar", PLACE), ("una hora", TIME)):
        steps = ask(q, KEYS, VALUES)
        print(f"Busca {name}, q = {q}")
        print(f"  {'':9} {'q·k':>6} {'entre 2':>8} {'exp':>7} {'peso':>6}")
        for i, w in enumerate(WORDS):
            print(f"  {w:9} {steps['products'][i]:6.1f} {steps['scaled'][i]:8.1f} {steps['exp'][i]:7.2f} {steps['weights'][i]:6.3f}")
        print("  mezcla:", steps["mix"])
    rng = np.random.default_rng(20)
    E, position = rng.normal(size=(5, 4)), rng.normal(size=(5, 4))
    for name, p in (("sin posición", None), ("con posición", position)):
        print(f"Lo que recibe el punto final, {name}:")
        for sentence in ("del hospital al colegio .", "del colegio al hospital ."):
            print(f"  {sentence}  ", last_mix(sentence.split(), E, p))


if __name__ == "__main__":
    main()
