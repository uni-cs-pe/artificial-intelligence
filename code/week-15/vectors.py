"""Palabras como vectores: contar vecinas y comparar direcciones."""

import numpy as np

CORPUS = [s.split() for s in (
    "la brigada llega al hospital con agua",
    "la brigada llega a la clínica con agua",
    "el herido espera en el hospital",
    "el herido espera en la clínica",
    "la médica sale del hospital",
    "la médica sale de la clínica",
    "la brigada lleva agua y mantas",
    "el camión lleva mantas y agua",
    "el hospital pide agua",
    "la clínica pide mantas",
)]
SKIP = {"la", "el", "al", "a", "del", "de", "en", "con", "y"}  # aparecen junto a todo y no distinguen nada
SHOWN = ["hospital", "clínica", "agua", "mantas", "brigada"]


def context_vectors(sentences: list[list[str]], window: int = 2) -> tuple[list[str], np.ndarray]:
    """Una fila por palabra: cuántas veces tuvo cerca a cada una de las otras."""
    sentences = [[w for w in s if w not in SKIP] for s in sentences]
    words = sorted({w for s in sentences for w in s})
    index = {w: i for i, w in enumerate(words)}
    counts = np.zeros((len(words), len(words)))
    for s in sentences:
        for i, w in enumerate(s):
            for j in range(max(0, i - window), min(len(s), i + window + 1)):
                if j != i:
                    counts[index[w], index[s[j]]] += 1
    return words, counts


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """El coseno del ángulo: 1 si apuntan al mismo lado, 0 si son perpendiculares."""
    return float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def table(words: list[str], vectors: np.ndarray, shown: list[str]) -> np.ndarray:
    rows = [vectors[words.index(w)] for w in shown]
    return np.array([[cosine(a, b) for b in rows] for a in rows])


def main() -> None:
    words, counts = context_vectors(CORPUS)
    print(f"{len(words)} palabras; cada una es un vector de {counts.shape[1]} números")
    for w in ("hospital", "clínica", "mantas"):
        print(f"cerca de {w}:", "  ".join(f"{words[j]} {n:.0f}" for j, n in enumerate(counts[words.index(w)]) if n))
    print(f"{'coseno':9}" + "".join(f"{w:>10}" for w in SHOWN))
    for w, row in zip(SHOWN, table(words, counts, SHOWN)):
        print(f"{w:9}" + "".join(f"{v:10.2f}" for v in row))
    E = np.array([[0.1, 0.9], [0.7, 0.2], [0.4, 0.4]])
    print("Fila 1 de E:", E[1], "  Uno en la posición 1, por E:", np.array([0, 1, 0]) @ E)


if __name__ == "__main__":
    main()
