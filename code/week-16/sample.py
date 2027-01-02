"""Cuántos quedaron fuera, si nadie los visitó: una muestra al azar de los no elegidos."""

import numpy as np

from label import CAPACITY, MODELS, features, fit_line, people, predict, top
from small import margin


def fnr_from_sample(tp: int, left_out: int, sampled: int, found: int) -> tuple[float, float, float]:
    """La FNR estimada y los extremos de su intervalo de 95 %."""
    rate = found / sampled
    m = margin(rate, sampled)
    return tuple(left_out * r / (tp + left_out * r) for r in (rate, max(0.0, rate - m), rate + m))


def program(seed: int = 16, n: int = 20000) -> dict[str, np.ndarray]:
    """El programa de visitas que predice gasto: a quién elige y quién lo necesitaba."""
    rng = np.random.default_rng(seed)
    train, test = people(n, rng), people(n, rng)
    target, zone = MODELS["predice gasto"]
    score = predict(fit_line(features(train, zone), train[target]), features(test, zone))
    return {"score": score, "chosen": top(score), "needs": test["need"] >= np.quantile(test["need"], 1 - CAPACITY), "zona": test["zona"]}


def audit(d: dict[str, np.ndarray], zone: str, size: int, rng: np.random.Generator, at_random: bool = True) -> tuple[float, float, float]:
    """Visita a `size` no elegidos de la zona: al azar, o los que quedaron más cerca del corte."""
    here = d["zona"] == zone
    out = np.flatnonzero(here & ~d["chosen"])
    picked = rng.choice(out, size, replace=False) if at_random else out[np.argsort(-d["score"][out])[:size]]
    return fnr_from_sample(int(np.sum(here & d["chosen"] & d["needs"])), len(out), size, int(d["needs"][picked].sum()))


def true_fnr(d: dict[str, np.ndarray], zone: str) -> float:
    sick = (d["zona"] == zone) & d["needs"]
    return float(np.mean(~d["chosen"][sick]))


def main() -> None:
    print("A mano: 150 aciertos, 800 fuera, 100 visitados al azar, 10 lo necesitaban")
    print("  FNR estimada {:.3f}, entre {:.3f} y {:.3f}".format(*fnr_from_sample(150, 800, 100, 10)))
    d = program()
    print("El programa que predice gasto, con 400 visitas a no elegidos en cada zona")
    print("zona   verdadera  al azar           intervalo  los más cercanos al corte")
    rng = np.random.default_rng(16)
    for zone in ("cerca", "lejos"):
        value, low, high = audit(d, zone, 400, rng)
        print(f"{zone:6} {true_fnr(d, zone):9.3f} {value:8.3f}    {low:.3f} a {high:.3f} {audit(d, zone, 400, rng, False)[0]:26.3f}")
    hits = {z: np.mean([low <= true_fnr(d, z) <= high for _, low, high in (audit(d, z, 400, rng) for _ in range(2000))]) for z in ("cerca", "lejos")}
    print("El intervalo contiene al valor verdadero: " + ", ".join(f"{z} {h:.1%}" for z, h in hits.items()))


if __name__ == "__main__":
    main()
