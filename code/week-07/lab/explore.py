"""Usar lo que se escribió en planner.py. Corre cuando está completo."""

from bridge import KB, RULES
from logic import to_cnf
from planner import ask, backward_search, impossible_rescue, rescue_problem
from planning import astar, h_max

print("Preguntas a la base del puente")
for label, kb in (("con la réplica", KB), ("sin ese dato", ("and", *RULES))):
    print(f"  {label:15}", {x: ask(to_cnf(kb), x) for x in ("c", "s", "k")})

# Un barrio inventado: la ambulancia no puede salir hasta que la máquina despeje.
roads = [("hospital", "plaza"), ("plaza", "mercado"), ("mercado", "colegio"), ("plaza", "colegio")]
debris = [("hospital", "plaza"), ("plaza", "colegio")]
problem = rescue_problem(roads, debris, {"maquina": "mercado", "ambulancia": "hospital"}, {"ana": "mercado"}, "hospital")
plan = backward_search(problem, impossible_rescue)
print("\nUn rescate")
print("  " + "\n  ".join(a.name for a in plan.steps))
for name, p in (("hacia atrás", backward_search(problem)), ("hacia atrás, sin imposibles", plan),
                ("hacia adelante, cero", astar(problem)), ("hacia adelante, h_max", astar(problem, h_max))):
    print(f"  {name:28} {p.cost} pasos {p.expanded:6} expandidos")

# Para pensar: hacia atrás se expanden muchos más nodos que hacia adelante. Impriman
# algunos de los conjuntos que genera. ¿Cuántos estados distintos cumple cada uno?
