"""Las tasas de error de un sistema, grupo por grupo."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Rates:
    """Lo que dice una matriz de confusión de un grupo."""

    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def prevalence(self) -> float:  # cuántos lo necesitan
        return (self.tp + self.fn) / (self.tp + self.fp + self.fn + self.tn)

    @property
    def selected(self) -> float:  # a cuántos se elige
        return (self.tp + self.fp) / (self.tp + self.fp + self.fn + self.tn)

    @property
    def fnr(self) -> float:  # de los que lo necesitan, cuántos quedan fuera
        return self.fn / (self.tp + self.fn)

    @property
    def fpr(self) -> float:  # de los que no, cuántos entran
        return self.fp / (self.fp + self.tn)

    @property
    def precision(self) -> float:  # de los elegidos, cuántos lo necesitan
        return self.tp / (self.tp + self.fp)


def by_group(chosen: np.ndarray, needs: np.ndarray, group: np.ndarray) -> dict[str, Rates]:
    return {str(g): Rates(*(int(np.sum(m & (group == g))) for m in (chosen & needs, chosen & ~needs, ~chosen & needs, ~chosen & ~needs)))
            for g in np.unique(group)}


def show(table: dict[str, Rates]) -> None:
    print(f"{'zona':8} {'lo necesitan':>13} {'elegidos':>9} {'quedan fuera':>13} {'entran sin':>11} {'precision':>10}")
    for g, r in table.items():
        print(f"{g:8} {r.prevalence:13.3f} {r.selected:9.3f} {r.fnr:13.3f} {r.fpr:11.3f} {r.precision:10.3f}")


if __name__ == "__main__":
    print("Dos zonas de 1000 personas, con las cuentas puestas a mano")
    show({"cerca": Rates(160, 40, 40, 760), "lejos": Rates(50, 50, 50, 850)})
    both = Rates(210, 90, 90, 1610)
    print(f"Las dos juntas: accuracy {(both.tp + both.tn) / 2000:.3f}, quedan fuera {both.fnr:.3f}")
