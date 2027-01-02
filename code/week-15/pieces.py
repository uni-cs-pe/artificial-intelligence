"""Partir palabras en pedazos: unir, una y otra vez, el par de vecinos más frecuente."""

from collections import Counter

END = "_"  # marca el final de la palabra, para distinguir «sal» de «sal…»
CORPUS = {"sale": 5, "salen": 3, "salida": 2, "llega": 4, "llegan": 2}

type Words = dict[tuple[str, ...], int]


def pairs(words: Words) -> Counter:
    """Cuántas veces aparece cada par de pedazos vecinos, según la frecuencia de cada palabra."""
    count = Counter()
    for pieces, times in words.items():
        for pair in zip(pieces, pieces[1:]):
            count[pair] += times
    return count


def merge(pieces: tuple[str, ...], pair: tuple[str, str]) -> tuple[str, ...]:
    """Reemplaza cada aparición del par, de izquierda a derecha, por un solo pedazo."""
    out, i = [], 0
    while i < len(pieces):
        if pieces[i:i + 2] == pair:
            out.append(pieces[i] + pieces[i + 1])
            i += 2
        else:
            out.append(pieces[i])
            i += 1
    return tuple(out)


def learn(corpus: dict[str, int], merges: int) -> tuple[list[tuple[tuple[str, str], int]], list[Words]]:
    """Las uniones elegidas, con su cuenta, y cómo quedan las palabras después de cada una."""
    words = {(*word, END): times for word, times in corpus.items()}
    rules, states = [], [words]
    for _ in range(merges):
        count = pairs(words)
        # Los empates se deciden por orden alfabético, para que el resultado se repita.
        best = min(count, key=lambda pair: (-count[pair], pair))
        rules.append((best, count[best]))
        words = {merge(pieces, best): times for pieces, times in words.items()}
        states.append(words)
    return rules, states


def split(word: str, rules: list[tuple[tuple[str, str], int]]) -> tuple[str, ...]:
    """Parte una palabra cualquiera: aplica las uniones en el orden en que se aprendieron."""
    pieces = (*word, END)
    for pair, _ in rules:
        pieces = merge(pieces, pair)
    return pieces


def main() -> None:
    rules, states = learn(CORPUS, 6)
    for i, ((a, b), times) in enumerate(rules, start=1):
        print(f"Unión {i}: {a} + {b} → {a + b} ({times} veces)")
    print("El corpus queda así:", "  ".join("·".join(w) for w in states[-1]))
    for word in ("salega", "llegada"):
        print(f"Una palabra nueva, {word}:", "·".join(split(word, rules)))


if __name__ == "__main__":
    main()
