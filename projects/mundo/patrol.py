"""La patrulla: decidir por dónde avanzar cuando las réplicas cambian el camino."""

from dataclasses import dataclass

import numpy as np

from .city import City


@dataclass(frozen=True)
class Patrol:
    """Un MDP sobre la ciudad. La brigada quiere llegar a `goal`.

    El estado es la esquina y la acción, la vecina a la que quiere ir. Con
    probabilidad `slip` una réplica la desvía a otra vecina al azar, y paga el
    tiempo de la calle que de verdad recorrió. La recompensa es el tiempo en
    minutos con signo negativo, más `prize` al llegar y menos `penalty` si entra
    a una esquina de `danger`. El episodio termina en `goal`.
    """

    city: City
    goal: int
    danger: frozenset[int] = frozenset()
    slip: float = 0.2
    prize: float = 20.0
    penalty: float = 10.0
    gamma: float = 0.95

    @property
    def states(self) -> range:
        return range(len(self.city))

    def is_terminal(self, state: int) -> bool:
        return state == self.goal

    def actions(self, state: int) -> list[int]:
        """Acciones posibles. Vacía en la meta y en una esquina sin salida."""
        if self.is_terminal(state):
            return []
        return [b for b, _ in self.city.neighbors(state)]

    def reward(self, state: int, following: int) -> float:
        value = -self.city.streets[state][following] / 60
        if following == self.goal:
            value += self.prize
        if following in self.danger:
            value -= self.penalty
        return value

    def transitions(self, state: int, action: int) -> list[tuple[float, int, float]]:
        """Lista de (probabilidad, estado siguiente, recompensa)."""
        options = self.actions(state)
        if action not in options:
            raise ValueError(f"la acción {action} no es posible en {state}")
        others = [b for b in options if b != action]
        if not others:
            return [(1.0, action, self.reward(state, action))]
        rows = [(1 - self.slip, action, self.reward(state, action))]
        rows += [(self.slip / len(others), b, self.reward(state, b)) for b in others]
        return rows

    def step(self, state: int, action: int, rng: np.random.Generator) -> tuple[int, float, bool]:
        """Ejecuta una acción: devuelve (estado siguiente, recompensa, terminó)."""
        rows = self.transitions(state, action)
        k = int(rng.choice(len(rows), p=[p for p, _, _ in rows]))
        _, following, reward = rows[k]
        return following, reward, self.is_terminal(following)
