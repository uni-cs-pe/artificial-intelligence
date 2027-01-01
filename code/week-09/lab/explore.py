"""Consultar el edificio. Corre cuando inference.py está completo."""

from building import BUILDING
from inference import enumerate_query, explaining_away, most_probable_world

print("P(daño | evidencia)")
for evidence in ({}, {"grietas": "sí"}, {"alarma": "sí"}, {"alarma": "no"}, {"alarma": "no", "olor": "sí"},
                 {"alarma": "no", "olor": "sí", "luz": "no"}):
    answer = enumerate_query(BUILDING, ["daño"], evidence)
    label = ", ".join(f"{x}={v}" for x, v in evidence.items()) or "sin evidencia"
    print(f"  {label:30}", "  ".join(f"{d} {p:.3f}" for (d,), p in answer.items()))

print("\nUna causa explica a la otra: ¿por qué no sonó la alarma si huele a gas?")
effect = {"alarma": "no", "olor": "sí"}
for luz in ("sí", "no"):
    p = enumerate_query(BUILDING, ["fuga"], effect | {"luz": luz})[("sí",)]
    print(f"  P(fuga | huele, no suena, luz={luz}) = {p:.3f}")

print("\nHay daño parcial. ¿Fue por la edad o por el sismo?")
a, b, c = explaining_away(BUILDING, ("edad", "antiguo"), ("sismo", "fuerte"), ("daño", "parcial"))
print(f"  P(antiguo) = {a:.3f}   con daño: {b:.3f}   y además sismo fuerte: {c:.3f}")

seen = {"alarma": "sí"}
world, p = most_probable_world(BUILDING, seen)
print(f"\nSuena la alarma. El mundo más probable ({p:.3f}):\n  ", world)
print("El valor más probable de cada variable, por separado:\n  ",
      {x: max(BUILDING.domains[x], key=lambda v: enumerate_query(BUILDING, [x], seen)[(v,)]) for x in BUILDING.names})

# Para pensar: ¿por qué no coinciden? ¿Cuántos mundos tiene el edificio, y cuántos se
# recorren cuando se sabe que no hay luz?
