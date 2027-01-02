"""El ciclo completo de un agente: el texto crece con cada acción, cada resultado y cada rechazo.

El modelo de lenguaje lo reemplaza un programa que lee ese texto. Así se puede
seguir el ciclo sin depender de un servicio, y comparar tres maneras de
reaccionar a un rechazo.
"""

from collections.abc import Callable

import numpy as np

from agent import CALLS, SKILLS, Plan, propose, verify

type Model = Callable[[list[str], Plan | None, np.random.Generator], Plan]


def independent(text: list[str], last: Plan | None, rng: np.random.Generator) -> Plan:
    """No lee los motivos: cada intento empieza de cero."""
    return propose(rng)


def corrects(text: list[str], last: Plan | None, rng: np.random.Generator) -> Plan:
    """Cambia solo lo que el último rechazo nombra, sea la emergencia o su brigada."""
    fresh = propose(rng)
    if last is None:
        return fresh
    return {call: fresh[call] if call in text[-1] or last[call] in text[-1] else last[call] for call in last}


def insists(text: list[str], last: Plan | None, rng: np.random.Generator) -> Plan:
    """Ocho de cada diez veces repite lo que ya había propuesto."""
    return last if last is not None and rng.random() < 0.8 else propose(rng)


def write(plan: Plan) -> str:
    return ", ".join(f"{call} → {brigade}" for call, brigade in plan.items())


def run(model: Model, rng: np.random.Generator, tries: int = 10) -> tuple[Plan | None, list[str]]:
    """Devuelve el plan aceptado, o None, y todo el texto que se acumuló."""
    text = ["OBJETIVO  repartir " + ", ".join(CALLS),
            "ACCIÓN    consultar habilidades",
            "RESULTADO " + "; ".join(f"{b}: {' y '.join(sorted(s))}" for b, s in SKILLS.items())]
    plan = None
    for _ in range(tries):
        plan = model(text, plan, rng)
        text.append("PROPUESTA " + write(plan))
        problems = verify(plan)
        if not problems:
            return plan, [*text, "ACEPTADA"]
        text.append("RECHAZO   " + "; ".join(problems))
    return None, [*text, "SIN PLAN  decide una persona"]


def main() -> None:
    for line in run(corrects, np.random.default_rng(4))[1]:
        print(line)
    print(f"{'entregan un plan válido':30}" + "".join(f"{f'hasta {m}':>12}" for m in (1, 3, 10)))
    for name, model in (("intentos independientes", independent), ("corrige lo rechazado", corrects), ("insiste", insists)):
        rng = np.random.default_rng(0)
        rates = [np.mean([run(model, rng, m)[0] is not None for _ in range(5000)]) for m in (1, 3, 10)]
        print(f"{name:30}" + "".join(f"{100 * r:11.1f}%" for r in rates))


if __name__ == "__main__":
    main()
