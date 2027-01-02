"""Un río con tres niveles que nadie mide: solo se ve el color del agua. Números inventados."""

import numpy as np

from hmm import HMM, filter_beliefs, smooth, viterbi

RIVER = HMM(
    states=("bajo", "medio", "crecido"),
    signals=("clara", "turbia"),
    start=np.array([0.6, 0.3, 0.1]),
    move=np.array([[0.7, 0.3, 0.0], [0.2, 0.6, 0.2], [0.0, 0.3, 0.7]]),
    sense=np.array([[0.9, 0.1], [0.5, 0.5], [0.1, 0.9]]),
)
CLEAR, MUDDY = 0, 1
SEEN = [CLEAR, MUDDY, MUDDY, MUDDY]


def stages(hmm: HMM, seen) -> list[dict]:
    """Cada paso del filtro con sus números de en medio: lo que se espera, el producto y la creencia."""
    rows, guess = [], hmm.start
    for e in seen:
        joint = guess * hmm.sense[:, e]
        rows.append({"signal": e, "guess": guess, "joint": joint, "z": joint.sum(), "belief": joint / joint.sum()})
        guess = rows[-1]["belief"] @ hmm.move
    return rows


def main() -> None:
    def line(v, d=4):
        return " ".join(f"{x:8.{d}f}" for x in v)

    print(f"{'':22}" + " ".join(f"{s:>8}" for s in RIVER.states))
    for t, r in enumerate(stages(RIVER, SEEN), 1):
        print(f"{t} se espera           {line(r['guess'])}")
        print(f"  agua {RIVER.signals[r['signal']]:6}, creencia{line(r['belief'])}   Z = {r['z']:.4f}")
    print("\nViterbi, señal por señal")
    for t in range(1, len(SEEN) + 1):
        path, log_p = viterbi(RIVER, SEEN[:t])
        print(f"  con {t}: {', '.join(RIVER.states[s] for s in path):36} {np.exp(log_p):.6f}")
    for name, rows in (("filtrado", filter_beliefs(RIVER, SEEN)[0]), ("suavizado", smooth(RIVER, SEEN))):
        print(f"{name:9} {', '.join(RIVER.states[s] for s in rows.argmax(axis=1))}")


if __name__ == "__main__":
    main()
