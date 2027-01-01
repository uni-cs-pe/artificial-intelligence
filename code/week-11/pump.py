"""La bomba de agua: dos estados que no se ven y un sensor de presión. Números inventados."""

import numpy as np

from hmm import HMM, filter_beliefs, predict, simulate, smooth, viterbi

PUMP = HMM(
    states=("bien", "falla"),
    signals=("normal", "baja"),
    start=np.array([0.9, 0.1]),
    move=np.array([[0.9, 0.1], [0.2, 0.8]]),
    sense=np.array([[0.9, 0.1], [0.3, 0.7]]),
)
NORMAL, LOW = 0, 1
SEEN = [LOW, LOW, NORMAL, LOW]


def steps_until_wrong(hmm: HMM, signal: int, limit: int = 5000) -> int:
    """El primer paso en que filtrar SIN normalizar se aleja más de 0.01 de la respuesta correcta."""
    right, _ = filter_beliefs(hmm, [signal] * limit)
    joint = hmm.start * hmm.sense[:, signal]
    for t in range(limit):
        if joint.sum() == 0 or abs(joint[1] / joint.sum() - right[t, 1]) > 0.01:
            return t + 1
        joint = (joint @ hmm.move) * hmm.sense[:, signal]
    return 0


def compare(hmm: HMM, runs: int = 5000, steps: int = 6) -> dict[str, tuple[float, float]]:
    """Con semillas 0, 1, ...: (fracción de pasos acertados, fracción de secuencias acertadas completas)."""
    hits = {"filtrado": [], "suavizado": [], "Viterbi": []}
    for seed in range(runs):
        states, seen = simulate(hmm, steps, np.random.default_rng(seed))
        answers = (filter_beliefs(hmm, seen)[0].argmax(axis=1), smooth(hmm, seen).argmax(axis=1), viterbi(hmm, seen)[0])
        for name, answer in zip(hits, answers):
            hits[name].append(np.array(answer) == np.array(states))
    return {name: (float(np.mean(h)), float(np.mean(np.all(h, axis=1)))) for name, h in hits.items()}


def main() -> None:
    beliefs, scales = filter_beliefs(PUMP, SEEN)
    later = smooth(PUMP, SEEN)
    path, log_p = viterbi(PUMP, SEEN)
    print("P(falla)        ", " ".join(f"{PUMP.signals[e]:>7}" for e in SEEN))
    print("filtrado        ", " ".join(f"{p:7.4f}" for p in beliefs[:, 1]))
    print("suavizado       ", " ".join(f"{p:7.4f}" for p in later[:, 1]))
    print("Viterbi         ", " ".join(f"{PUMP.states[s]:>7}" for s in path))
    print(f"P(señales) = {scales.prod():.6f}   P(secuencia, señales) = {np.exp(log_p):.6f}")
    for k in (1, 2, 5, 20):
        print(f"Dentro de {k:2} pasos: P(falla) = {predict(PUMP, beliefs[-1], k)[1]:.4f}")
    print("Con señales bajas y sin normalizar, la respuesta deja de servir en el paso", steps_until_wrong(PUMP, LOW))
    print("\n5000 corridas de 6 pasos   pasos acertados   secuencias completas")
    for name, (by_step, whole) in compare(PUMP).items():
        print(f"{name:25} {by_step:16.1%} {whole:22.1%}")


if __name__ == "__main__":
    main()
