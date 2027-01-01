"""Laboratorio 9: inferencia por enumeración, sin guardar la conjunta.

`query` de los apuntes arma los 2^n mundos, sirve para una variable binaria y
después suma. Aquí las variables tienen cualquier dominio, se pregunta por varias
a la vez y los mundos se recorren de a uno, con recursión.
"""


def enumerate_worlds(net, evidence):
    """Genera pares (mundo, probabilidad): los mundos compatibles con la evidencia.

    Un mundo es un diccionario con todas las variables. Se asigna una variable por
    nivel de recursión, en el orden de net.names, multiplicando la probabilidad al
    bajar. Las ramas de probabilidad 0 se cortan: no se generan.
    """
    # TODO 1: con `yield`. ¿Por qué al llegar a una variable ya se sabe el valor
    # de sus padres? El que recibe un mundo puede guardarlo: hay que dar una copia.
    raise NotImplementedError


def enumerate_query(net, names, evidence=None):
    """P(names | evidence): un diccionario {(valor de cada nombre, en orden): probabilidad}.

    Tiene una entrada por cada combinación de valores, aunque sea 0. Si la evidencia
    tiene probabilidad 0, lanza ValueError.
    """
    # TODO 2
    raise NotImplementedError


def most_probable_world(net, evidence=None):
    """(mundo, P(mundo | evidencia)) del mundo completo más probable."""
    # TODO 3: ¿es lo mismo que elegir el valor más probable de cada variable por separado?
    raise NotImplementedError


def explaining_away(net, cause, other, effect):
    """Cuánto explica una causa a la otra. Cada argumento es un par (variable, valor).

    Devuelve P(cause), P(cause | effect) y P(cause | effect, other).
    """
    # TODO 4
    raise NotImplementedError
