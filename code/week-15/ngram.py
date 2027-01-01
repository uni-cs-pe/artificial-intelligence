"""Un modelo de bigramas de palabras: contar pares y predecir la siguiente."""

import numpy as np

END = "."


class Bigram:
    """P(siguiente | actual) con suavizado: se suma k a cada conteo."""

    def __init__(self, sentences: list[list[str]], vocabulary: list[str], k: float = 0.0):
        self.words = vocabulary
        self.index = {w: i for i, w in enumerate(vocabulary)}
        self.counts = np.zeros((len(vocabulary), len(vocabulary)))
        for sentence in sentences:
            # Cada oración termina en punto, y el punto también hace de inicio.
            for a, b in zip([END, *sentence], sentence):
                self.counts[self.index[a], self.index[b]] += 1
        total = self.counts + k
        self.P = total / np.maximum(total.sum(axis=1, keepdims=True), 1e-300)

    def probabilities(self, sentence: list[str]) -> np.ndarray:
        """La probabilidad que se le dio a cada palabra de la oración, en su turno."""
        ids = [self.index[w] for w in [END, *sentence]]
        return self.P[ids[:-1], ids[1:]]

    def generate(self, rng: np.random.Generator, limit: int = 20) -> list[str]:
        out = [END]
        while len(out) <= limit and (len(out) == 1 or out[-1] != END):
            out.append(self.words[rng.choice(len(self.words), p=self.P[self.index[out[-1]]])])
        return out[1:]


def perplexity(probabilities: np.ndarray) -> float:
    """exp del promedio de -log P. Con n opciones iguales, da n."""
    with np.errstate(divide="ignore"):
        return float(np.exp(-np.log(probabilities).mean()))


TOY = [s.split() for s in ("la brigada llega al hospital .",
                           "la brigada sale del hospital .",
                           "la ambulancia llega al colegio .")]


def main() -> None:
    words = sorted({w for s in TOY for w in s})
    test = "la ambulancia sale del hospital .".split()
    print("Vocabulario:", len(words), "palabras")
    for k in (0, 1, 0.1):
        model = Bigram(TOY, words, k)
        row = model.P[model.index["la"]]
        print(f"k = {k:3}: P(brigada | la) = {row[model.index['brigada']]:.3f}   "
              f"P(sale | ambulancia) = {model.P[model.index['ambulancia'], model.index['sale']]:.3f}   "
              f"perplejidad en '{' '.join(test)}' {perplexity(model.probabilities(test)):.2f}")


if __name__ == "__main__":
    main()
