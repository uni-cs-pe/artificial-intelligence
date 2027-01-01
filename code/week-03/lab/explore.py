"""Medir en los mismos 30 sudokus. Corre cuando sudoku.py está completo."""

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))  # para importar csp.py

from csp import CSP, backtrack, different
from sudoku import peers, solutions, start_domains

LIMIT = 20_000


def as_csp(text):
    csp = CSP(dict(enumerate(start_domains(text))))
    for a in range(81):
        for b in peers(a):
            if a < b:
                csp.add(a, b, different)
    return csp


groups = {}
for line in (Path(__file__).parent / "puzzles.txt").read_text(encoding="utf-8").split("\n"):
    if line and not line.startswith("#"):
        level, text = line.split()
        groups.setdefault(level, []).append(text)

print(f"Restricciones: {sum(len(r) for r in as_csp('.' * 81).rules.values()) // 2}")
print("Asignaciones: mediana y máximo. 'Sin buscar' cuenta los que salen solo propagando")
print(f"{'nivel':8} {'pistas':>6} {'csp.py: FC y MRV':>18} {'propagando':>14} {'sin buscar':>11} {'un solo lugar':>15} {'sin buscar':>11}")
for level, texts in groups.items():
    base = [backtrack(as_csp(t), forward=True, mrv=True, limit=LIMIT).assignments for t in texts]
    plain = [solutions(t, hidden=False)[1] for t in texts]
    full = [solutions(t)[1] for t in texts]
    pair = lambda xs: f"{statistics.median(xs):.0f} / {max(xs)}"
    clues = statistics.mean(81 - t.count(".") for t in texts)
    print(f"{level:8} {clues:6.0f} {pair(base):>18} {pair(plain):>14} {plain.count(0):11} {pair(full):>15} {full.count(0):11}")

# Para pensar: csp.py cuenta también las casillas que solo tienen un valor posible.
# ¿Cuántas asignaciones hace como mínimo? Comparen los tiempos, no solo las cuentas.
