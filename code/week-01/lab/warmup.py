"""Python para quien viene de C++. Leer, predecir la salida y recién entonces correr."""

from collections import deque
from dataclasses import dataclass
import heapq


@dataclass(frozen=True)          # como un struct const: compara por valor y sirve de clave
class Corner:
    row: int
    col: int


# Un diccionario es como std::unordered_map, pero recuerda el orden de inserción.
minutes = {"Pisco": 0, "San Andrés": 9, "Paracas": 25}
for name, m in minutes.items():
    print(f"{name:12}{m:3} min")

# Listas por comprensión: "para cada x, si cumple, su cuadrado".
print([x * x for x in range(6) if x % 2 == 0])

# Una lista sirve de pila; deque, de cola; heapq mantiene el menor adelante.
queue = deque([1, 2, 3])
queue.append(4)
print(queue.popleft(), list(queue))
heap = [(7, "b"), (3, "c")]
heapq.heappush(heap, (5, "a"))
print(heapq.heappop(heap))

# Las variables son referencias: aquí hay UNA lista con dos nombres.
a = [1, 2]
b = a
b.append(3)
print(a, a is b)

print(Corner(1, 2) == Corner(1, 2), {Corner(1, 2): "aquí"}[Corner(1, 2)])
