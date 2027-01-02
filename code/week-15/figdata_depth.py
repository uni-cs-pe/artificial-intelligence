"""Escribe los datos de las demás figuras de la semana en figures/week-15/data/depth.json."""

import json
from pathlib import Path

import numpy as np

from agent import CALLS
from block import VARIANTS, through_layers, train_without
from decoding import WAYS, compare
from facts import NUMBERS, next_word
from lookup import KEYS, PLACE, TIME, VALUES, WORDS, ask
from loop import corrects, run
from ngram import END, Bigram, perplexity
from permissions import GUARDS, REPORTS, obedient_model
from pieces import CORPUS as PIECES, learn
from reports import INDEX, VOCABULARY, trained
from transformer import forward
from vectors import CORPUS, SHOWN, context_vectors, table

OUT = Path(__file__).parents[2] / "figures" / "week-15" / "data"


def written(seed: int, start: str) -> list[dict]:
    """Un parte generado con T = 1, con las tres palabras más probables en cada paso."""
    params, rng = trained()[1], np.random.default_rng(seed)
    text, steps = [END, *start.split()], []
    while len(steps) == 0 or text[-1] != END:
        p = forward(params, np.array([[INDEX[w] for w in text]]))[0][0, -1]
        chosen = VOCABULARY[rng.choice(len(p), p=p)]
        best = [VOCABULARY[i] for i in np.argsort(-p, kind="stable")[:4]]
        steps.append({"top": [[w, round(float(p[INDEX[w]]), 4)] for w in best], "chosen": chosen, "p": round(float(p[INDEX[chosen]]), 4)})
        text.append(chosen)
    return steps


def main() -> None:
    rules, states = learn(PIECES, 6)
    words, counts = context_vectors(CORPUS)
    bigram: Bigram = trained()[0]
    after_al = np.concatenate([bigram.probabilities(s)[[w == "al" for w in [END, *s[:-1]]]] for s in trained()[4]])
    layers = [1, 2, 4, 8, 16, 32, 64]
    data = {
        "pieces": {"times": list(PIECES.values()), "rules": [[a, b, n] for (a, b), n in rules], "states": [[list(w) for w in s] for s in states]},
        "near": {"words": SHOWN, "cosine": table(words, counts, SHOWN).round(6).tolist()},
        "lookup": {"words": WORDS, "keys": KEYS.tolist(), "values": VALUES.tolist(),
                   "heads": [{"q": q.tolist(), **{k: np.round(v, 4).tolist() for k, v in ask(q, KEYS, VALUES).items()}} for q in (PLACE, TIME)]},
        "curves": {name: [[t, round(v, 4)] for t, v in train_without(piece)[1]] for name, piece in VARIANTS.items()},
        "bigram_after_al": perplexity(after_al),
        "layers": {"n": layers, "plain": [round(through_layers(n, False)[1], 5) for n in layers],
                   "residual": [round(through_layers(n, True)[1], 5) for n in layers]},
        "written": written(1, "la brigada norte salió del"),
        "ways": {k: [round(a, 4), b] for k, (a, b) in compare().items()}, "way_names": list(WAYS),
        "facts": {name: [round(next_word(text)[w], 4) for w in NUMBERS] for name, text in
                  (("puma", "puma tiene"), ("suri", "suri tiene"), ("nota", "nota molle tiene cinco . suri tiene"))},
        "numbers": NUMBERS, "calls": list(CALLS),
        "loop": run(corrects, np.random.default_rng(4))[1],
        "guards": {name: [not check(obedient_model(text)) for check in GUARDS.values()] for name, text in REPORTS.items()},
    }
    (OUT / "depth.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
