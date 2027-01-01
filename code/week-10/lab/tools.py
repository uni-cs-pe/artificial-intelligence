"""Laboratorio 10: elegir bien el orden y otra forma de muestrear.

Los apuntes dan la eliminación con un orden escrito a mano, y dos muestreos que
generan cada mundo desde cero. Aquí se decide el orden con una regla, se tira lo
que no hace falta y se muestrea cambiando una variable por vez.
"""


def relevant_variables(net, x, evidence):
    """El conjunto de variables que pueden influir en P(x | evidence).

    Son x, las de la evidencia y todos sus antepasados. Las demás se pueden borrar.
    """
    # TODO 1
    raise NotImplementedError


def greedy_order(net, x, evidence):
    """Un orden para eliminar las variables ocultas, elegido paso a paso.

    En cada paso sale la variable cuyo producto de factores, ANTES de sumarla,
    menciona menos variables; si hay empate, la primera en net.names. No hace falta
    multiplicar nada: basta seguir qué variables menciona cada factor.
    """
    # TODO 2: la evidencia no aparece en ningún factor. ¿Qué factor queda después
    # de eliminar una variable?
    raise NotImplementedError


def conditional(net, x, world):
    """P(x = True | todas las demás variables como en `world`).

    Solo hacen falta la tabla de x y las de sus hijos. `world` no debe quedar cambiado.
    """
    # TODO 3
    raise NotImplementedError


def gibbs(net, x, evidence, n, rng, burn_in=100):
    """Gibbs sampling: estima P(x = True | evidence).

    Empieza con la evidencia fija y las ocultas al azar, 0.5 y 0.5. Una pasada vuelve
    a sortear cada variable oculta, en el orden de net.names, dadas TODAS las demás.
    Las primeras `burn_in` pasadas no cuentan; después, en cada una de `n` pasadas
    se anota el valor de x. Supone que ninguna probabilidad de la red es 0 ni 1.
    """
    # TODO 4
    raise NotImplementedError
