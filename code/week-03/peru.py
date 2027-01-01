"""El mapa completo: 25 departamentos con tres y con cuatro colores."""

from csp import ac3, backtrack, coloring, satisfied
from maps import BORDERS, EDGES

METHODS = {
    "Backtracking": {},
    "Forward checking": {"forward": True},
    "  con MRV": {"forward": True, "mrv": True},
    "  con MRV y LCV": {"forward": True, "mrv": True, "lcv": True},
}

if __name__ == "__main__":
    print(f"{len(BORDERS)} variables, {len(EDGES)} restricciones")
    for count in (3, 4):
        csp = coloring(BORDERS, EDGES, ["rojo", "verde", "azul", "oro"][:count])
        print(f"\nCon {count} colores")
        for name, options in METHODS.items():
            out = backtrack(csp, **options)
            assert out.solution is None or satisfied(csp, out.solution)
            print(f"{name:18} {out.assignments:7} asignaciones  {'solución' if out.solution else 'no hay solución'}")
        domains, revisions = ac3(csp)
        print(f"AC-3 al empezar: {revisions} revisiones, quita {sum(count - len(d) for d in domains.values())} valores")
