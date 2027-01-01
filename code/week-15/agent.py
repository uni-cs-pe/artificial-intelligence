"""Un agente con un generador poco fiable: proponer, verificar y corregir.

El generador hace el papel del modelo de lenguaje: reparte emergencias entre
brigadas de forma verosímil y sin garantía. El verificador no adivina: revisa
las restricciones una por una, como en la semana 3.
"""

import numpy as np

SKILLS = {"norte": {"médica", "rescate"}, "sur": {"bomberos"}, "puerto": {"rescate", "bomberos"}}
CALLS = {"derrumbe": ("rescate", 2), "incendio": ("bomberos", 2), "herido": ("médica", 1), "fuga": ("bomberos", 1)}
CAPACITY = 3  # horas por brigada

type Plan = dict[str, str]


def propose(rng: np.random.Generator) -> Plan:
    """Casi siempre elige una brigada que sabe hacerlo; a veces, cualquiera, o inventa una."""
    plan = {}
    for call, (skill, _) in CALLS.items():
        able = [b for b, s in SKILLS.items() if skill in s]
        options = able if rng.random() < 0.75 else [*SKILLS, "oeste"]
        plan[call] = options[rng.integers(len(options))]
    return plan


def verify(plan: Plan) -> list[str]:
    """Los motivos para rechazar el plan. Lista vacía: cumple todo."""
    problems = [f"falta {call}" for call in CALLS if call not in plan]
    hours = dict.fromkeys(SKILLS, 0)
    for call, brigade in plan.items():
        if call not in CALLS:
            problems.append(f"{call} no existe")
        elif brigade not in SKILLS:
            problems.append(f"la brigada {brigade} no existe")
        else:
            skill, needed = CALLS[call]
            hours[brigade] += needed
            if skill not in SKILLS[brigade]:
                problems.append(f"{brigade} no atiende {call}")
    return problems + [f"{b} trabaja {h} horas de {CAPACITY}" for b, h in hours.items() if h > CAPACITY]


def solve(rng: np.random.Generator, tries: int = 10) -> tuple[Plan | None, int]:
    """El ciclo del agente. Si no consigue un plan válido, lo dice: decide una persona."""
    for attempt in range(1, tries + 1):
        plan = propose(rng)
        if not verify(plan):
            return plan, attempt
    return None, tries


def main() -> None:
    rng = np.random.default_rng(4)
    for i in range(3):
        plan = propose(rng)
        print(f"Propuesta {i + 1}: " + ", ".join(f"{c} → {b}" for c, b in plan.items()))
        print("   ", "; ".join(verify(plan)) or "cumple todo")
    rng = np.random.default_rng(0)
    valid = np.mean([not verify(propose(rng)) for _ in range(20000)])
    print(f"Propuestas válidas de 20000: {100 * valid:.1f} %")
    for tries in (1, 3, 10):
        results = [solve(rng, tries)[0] for _ in range(20000)]
        print(f"Con {tries:2} intentos y verificador: entrega un plan válido {100 * np.mean([r is not None for r in results]):5.1f} %, "
              f"avisa que no pudo {100 * np.mean([r is None for r in results]):5.1f} %")


if __name__ == "__main__":
    main()
