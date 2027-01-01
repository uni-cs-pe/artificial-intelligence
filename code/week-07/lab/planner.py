"""Laboratorio 7: preguntar con tres respuestas y planificar desde la meta.

Los apuntes dan `dpll` y un planificador que avanza desde el estado inicial. Aquí
se usa el primero para responder de verdad, y se escribe otro que retrocede.
"""

from logic import negate
from planning import Action, Plan, Problem
from sat import dpll


def ask(kb, literal):
    """Qué dice la base de conocimiento (una CNF) sobre un literal, "p" o "-p".

    Devuelve "sí", "no", "no se sabe" o "contradicción" (la base no tiene modelos).
    """
    # TODO 1: con llamadas a dpll. ¿Cuántas hacen falta como mucho?
    raise NotImplementedError


def relevant(goal, action):
    """¿Sirve `action` como ÚLTIMO paso para cumplir `goal`, un conjunto de hechos?

    Debe aportar algo de lo que se busca y no borrar nada de lo que se busca.
    """
    # TODO 2
    raise NotImplementedError


def regress(goal, action):
    """Lo mínimo que tiene que ser cierto ANTES de `action` para que después valga `goal`."""
    # TODO 3
    raise NotImplementedError


def backward_search(problem, impossible=lambda goal: False):
    """El plan con menos pasos, buscando en amplitud desde la meta hacia el inicio.

    Un nodo es un conjunto de hechos por cumplir. ¿Cuándo se terminó? Los conjuntos
    para los que `impossible` devuelve True no entran a la frontera. Devuelve un
    Plan (steps en el orden en que se EJECUTAN, cost = número de pasos, expanded).
    Sin solución: Plan(None, float("inf"), expanded).
    """
    # TODO 4
    raise NotImplementedError


def rescue_problem(roads, debris, positions, patients, hospital):
    """Una máquina despeja escombros y una ambulancia lleva heridos al hospital.

    roads       lista de pares (x, y): calles de doble sentido
    debris      los pares de roads que empiezan con escombros
    positions   {"maquina": x, "ambulancia": y}
    patients    {"ana": x, ...}; la meta es que todos estén en `hospital`

    Los hechos se escriben así:
        "en(v,x)"      el vehículo o la persona v está en x
        "libre(x,y)"   se puede pasar de x a y (en doble sentido son dos hechos)
        "abordo(p)"    la persona p está en la ambulancia
        "vacia"        la ambulancia no lleva a nadie

    Las acciones, todas de costo 1:
        ir(v,x,y)        cualquiera de los dos vehículos, por una calle libre
        despejar(x,y)    la máquina, desde x; la calle queda libre en ambos sentidos
        subir(p,x)       con la ambulancia en x y vacía
        bajar(p,x)       con la ambulancia en x
    """
    # TODO 5: devolver un Problem.
    raise NotImplementedError


def impossible_rescue(goal):
    """¿Este conjunto de hechos no puede valer nunca en un rescate?

    Es imposible que un vehículo o una persona esté en dos lugares (a bordo también
    es un lugar), que haya dos personas a bordo, o una a bordo con la ambulancia vacía.
    """
    # TODO 6
    raise NotImplementedError
