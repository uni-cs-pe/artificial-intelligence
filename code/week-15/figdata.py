"""Escribe los datos de las figuras de la semana en figures/week-15/data/."""

import json
from pathlib import Path

import numpy as np

from attention import TOKENS, K, Q, V, attention
from ngram import END
from reports import INDEX, trained
from sampling import SCORES, WORDS, with_temperature
from transformer import forward

OUT = Path(__file__).parents[2] / "figures" / "week-15" / "data"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    mixed, weights = attention(Q, K, V)
    sentence = [END, *"la brigada sur salió del mercado con agua y volvió al".split()]
    inside = forward(trained()[1], np.array([[INDEX[w] for w in sentence]]))[1]
    data = {
        "tokens": TOKENS, "V": V.tolist(), "scores": (Q @ K.T).tolist(), "scaled": (Q @ K.T / np.sqrt(2)).tolist(),
        "weights": weights.tolist(), "mixed": mixed.tolist(),
        "sentence": sentence, "learned": inside["A"][0].round(4).tolist(),
        "words": WORDS, "temperature": {str(T): with_temperature(SCORES, T).tolist() for T in (0.5, 1.0, 2.0)},
    }
    (OUT / "language.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
