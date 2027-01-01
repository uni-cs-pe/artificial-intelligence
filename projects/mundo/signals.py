"""Señales ruidosas del celular de una persona que se mueve por la ciudad."""

from dataclasses import dataclass

import numpy as np

from .city import City


@dataclass(frozen=True)
class SignalModel:
    """El modelo oculto de Markov del que salen las señales.

    En cada paso la persona se queda donde está con probabilidad `stay` o pasa
    a una esquina vecina, todas igual de probables. Luego una antena reporta
    una esquina: la verdadera con probabilidad `hit`, una vecina con `near`
    (repartida entre las vecinas) o cualquiera de la ciudad con el resto.
    """

    stay: float = 0.4
    hit: float = 0.5
    near: float = 0.4

    def __post_init__(self) -> None:
        if not (0 <= self.stay <= 1 and self.hit >= 0 and self.near >= 0 and self.hit + self.near < 1):
            raise ValueError("probabilidades fuera de rango")

    def transition(self, city: City, node: int) -> dict[int, float]:
        """P(siguiente esquina | esquina actual)."""
        around = [b for b, _ in city.neighbors(node)]
        if not around:
            return {node: 1.0}
        row = {node: self.stay}
        for b in around:
            row[b] = (1 - self.stay) / len(around)
        return row

    def emission(self, city: City, node: int) -> dict[int, float]:
        """P(esquina reportada | esquina verdadera), para todas las esquinas."""
        around = [b for b, _ in city.neighbors(node)]
        noise = (1 - self.hit - self.near) / len(city)
        row = {n: noise for n in range(len(city))}
        row[node] += self.hit if around else self.hit + self.near
        for b in around:
            row[b] += self.near / len(around)
        return row


@dataclass(frozen=True)
class Track:
    """Un recorrido: las esquinas verdaderas y las que reportó la antena."""

    states: tuple[int, ...]
    signals: tuple[int, ...]


def _draw(rng: np.random.Generator, row: dict[int, float]) -> int:
    keys = sorted(row)
    p = np.array([row[k] for k in keys])
    return int(keys[rng.choice(len(keys), p=p / p.sum())])


def simulate_track(city: City, model: SignalModel, steps: int, seed: int) -> Track:
    """Simula `steps` pasos desde una esquina al azar (uniforme)."""
    rng = np.random.default_rng(seed)
    state = int(rng.integers(len(city)))
    states, signals = [], []
    for t in range(steps):
        if t > 0:
            state = _draw(rng, model.transition(city, state))
        states.append(state)
        signals.append(_draw(rng, model.emission(city, state)))
    return Track(tuple(states), tuple(signals))
