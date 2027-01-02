"""Los ejercicios resueltos: el camión cisterna, la falla que ninguna hora delata y cuándo avisar."""

import numpy as np

from hmm import HMM, filter_beliefs, predict, simulate, smooth
from pump import LOW, NORMAL, PUMP

HERE, AWAY = 0, 1
RIGHT = 0.8                                        # el vigilante acierta
LEAVE = 0.4                                        # P(salir en la hora siguiente)
RADIO = np.array([[RIGHT, 1 - RIGHT], [1 - RIGHT, RIGHT]])


def truck(hours_out: int = 3) -> HMM:
    """La salida dura exactamente hours_out horas: un estado por cada hora afuera. Empieza en la planta."""
    n = hours_out + 1
    move = np.zeros((n, n))
    move[0, 0], move[0, 1] = 1 - LEAVE, LEAVE
    for h in range(1, n):
        move[h, (h + 1) % n] = 1
    return HMM(("planta", *(f"fuera {h}" for h in range(1, n))), ("está", "no está"), np.eye(n)[0], move, RADIO[[0] + [1] * hours_out])


def short_truck(hours_out: int = 3) -> HMM:
    """Con un solo estado «fuera» que dura lo mismo en promedio."""
    back = 1 / hours_out
    return HMM(("planta", "fuera"), ("está", "no está"), np.array([1.0, 0.0]),
               np.array([[1 - LEAVE, LEAVE], [back, 1 - back]]), RADIO)


QUIET = [LOW, NORMAL, NORMAL, LOW, NORMAL, NORMAL, LOW, NORMAL]


def never_failed(hmm: HMM, seen) -> float:
    """P(bien en todos los pasos | señales): la historia sin fallas entre la suma de todas."""
    p = hmm.start[0] * hmm.sense[0, seen[0]]
    for e in seen[1:]:
        p *= hmm.move[0, 0] * hmm.sense[0, e]
    return float(p / filter_beliefs(hmm, seen)[1].prod())


def in_a_row(low: np.ndarray, n: int) -> np.ndarray:
    """En qué horas van n lecturas bajas seguidas."""
    return np.array([low[max(0, t - n + 1):t + 1].sum() == n for t in range(len(low))])


def rules(hours: int = 60_000, seed: int = 0) -> list[tuple[str, float, float, float, float]]:
    """Por cada n: la parte de las horas buenas y malas con aviso si se cuentan n bajas seguidas, y el umbral
    del filtro que avisa en la misma parte de las horas buenas, con su parte de las malas."""
    states, seen = simulate(PUMP, hours, np.random.default_rng(seed))
    bad, low = np.array(states) == 1, np.array(seen) == LOW
    p, rows = filter_beliefs(PUMP, seen)[0][:, 1], []
    for n in (1, 2, 3):
        alert = in_a_row(low, n)
        level = float(np.quantile(p[~bad], 1 - alert[~bad].mean()))
        rows.append((n, alert[~bad].mean(), alert[bad].mean(), level, (p > level)[bad].mean()))
    return rows


def from_calm(seen) -> list[float]:
    """P(falla) tras cada lectura, si antes hubo muchas horas de lecturas normales."""
    return filter_beliefs(PUMP, [NORMAL] * 50 + list(seen))[0][49:, 1].tolist()


def main() -> None:
    print("1. P(el camión está en la planta)")
    seen = [HERE, AWAY, AWAY, AWAY]
    for name, m in (("4 estados", truck()), ("2 estados", short_truck())):
        b = filter_beliefs(m, seen)[0]
        print(f"   {name}: " + " ".join(f"{x:.3f}" for x in b[:, 0]) + f"   en la hora 5, sin oír nada: {predict(m, b[-1], 1)[0]:.3f}")
    print("   salidas que duran 1, 2, 3 y más de 3 horas con 2 estados:", " ".join(f"{x:.3f}" for x in (1 / 3, 2 / 9, 4 / 27, 8 / 27)))

    print("2. Lecturas:", " ".join(PUMP.signals[e] for e in QUIET))
    later = smooth(PUMP, QUIET)[:, 1]
    print("   P(falla) suavizada:", " ".join(f"{x:.3f}" for x in later), f"  la mayor: {later.max():.3f}")
    print(f"   P(nunca falló | lecturas) = {never_failed(PUMP, QUIET):.4f}   producto de las ocho: {np.prod(1 - later):.4f}")

    print("3. P(falla) después de muchas lecturas normales, y de cada una de las que siguen")
    for seen in ([LOW, LOW, LOW], [LOW, NORMAL, LOW, LOW]):
        print(f"   {', '.join(PUMP.signals[e] for e in seen):26}", " ".join(f"{x:.4f}" for x in from_calm(seen)))
    print("   60,000 horas    buenas con aviso  fallas con aviso   umbral del filtro  fallas con aviso")
    for n, false, hit, level, same in rules():
        print(f"   {n} baja{'s' if n > 1 else ' '} seguidas{false:15.1%} {hit:17.1%} {level:19.3f} {same:17.1%}")


if __name__ == "__main__":
    main()
