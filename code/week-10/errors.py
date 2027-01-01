"""El error según el número de muestras, con 30 semillas por punto."""

import numpy as np

from factors import variable_elimination
from gas import GAS, SEEN
from sampling import likelihood_weighting, rejection_sampling

SEEDS = 30
SIZES = (100, 1_000, 10_000)
METHODS = {"rechazo": rejection_sampling, "likelihood weighting": likelihood_weighting}


def errors(method, net, x, evidence, exact: float, n: int) -> np.ndarray:
    """|estimación - exacto| con las semillas 0, 1, ... Sin muestras útiles, se responde 0.5."""
    out = []
    for seed in range(SEEDS):
        p, _ = method(net, x, evidence, n, np.random.default_rng(seed))
        out.append(abs((0.5 if np.isnan(p) else p) - exact))
    return np.array(out)


def rms(e: np.ndarray) -> float:
    """Raíz del error cuadrático medio."""
    return float(np.sqrt((e**2).mean()))


def main() -> None:
    exact = variable_elimination(GAS, "fuga", SEEN)
    print(f"P(fuga | alarma, llamada) = {exact:.4f}. Error típico con {SEEDS} semillas")
    print(f"{'muestras':>9} {'rechazo':>9} {'likelihood weighting':>21}")
    for n in SIZES:
        print(f"{n:9,} {rms(errors(rejection_sampling, GAS, 'fuga', SEEN, exact, n)):9.4f} "
              f"{rms(errors(likelihood_weighting, GAS, 'fuga', SEEN, exact, n)):21.4f}")


if __name__ == "__main__":
    main()
