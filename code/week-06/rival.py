"""Decidir con probabilidades: la ambulancia, un árbol con los tres tipos de nodo y lo que cuesta suponer mal al rival."""

from fractions import Fraction

from chance import choose, expectimax

F = Fraction


def route(p_bridge, p_clear) -> dict:
    """Minutos esperados de cada ruta. Son costos: se elige el menor."""
    return {"A, puente": 6 * p_bridge + 20 * (1 - p_bridge), "B, sin puente": 9 * p_clear + 11 * (1 - p_clear)}


# MAX elige, el azar decide y MIN responde.
MIXED = ("max", {
    "A": ("azar", [(F(1, 2), ("min", {1: 4, 2: 8})), (F(1, 2), ("min", {1: 9, 2: 6}))]),
    "B": ("azar", [(F(3, 4), ("min", {1: 7, 2: 6})), (F(1, 4), ("min", {1: 1, 2: 5}))]),
})

ROW = (1, 2, 9, 5)  # fila de monedas: por turnos, cada uno toma la de una punta


def reply(row, chance_low):
    """Turno del rival. Con `chance_low` None juega perfecto; si no, toma cada punta con probabilidad 1/2."""
    if not row:
        return 0
    left, right = -row[0] + ours(row[1:], chance_low), -row[-1] + ours(row[:-1], chance_low)
    return min(left, right) if chance_low is None else (left + right) * chance_low


def ours(row, chance_low):
    """Ventaja de MAX cuando le toca, contra el rival que supone."""
    return max(ends(row, chance_low).values()) if row else 0


def ends(row, chance_low) -> dict:
    return {"izquierda": row[0] + reply(row[1:], chance_low), "derecha": row[-1] + reply(row[:-1], chance_low)}


def outcome(row, model, actual, turn: int = 0):
    """Ventaja real de MAX si planea para el rival `model` y enfrente está `actual`."""
    if not row:
        return 0
    if turn == 0:
        options = ends(row, model)
        if max(options, key=options.get) == "izquierda":
            return row[0] + outcome(row[1:], model, actual, 1)
        return row[-1] + outcome(row[:-1], model, actual, 1)
    left, right = -row[0] + outcome(row[1:], model, actual), -row[-1] + outcome(row[:-1], model, actual)
    return min(left, right) if actual is None else (left + right) * actual


RIVALS = {"perfecto": None, "al azar": F(1, 2)}

if __name__ == "__main__":
    print("Ambulancia: minutos esperados si B está libre la mitad de las veces")
    for p in (F(1, 2), F(7, 10), F(4, 5), F(9, 10)):
        row = route(p, F(1, 2))
        print(f"puente en pie {float(p):.2f}:  A {float(row['A, puente']):5.1f}   B {float(row['B, sin puente']):5.1f}   va por {min(row, key=row.get)}")
    print("\nMAX, azar y MIN:", {a: str(expectimax(child)) for a, child in MIXED[1].items()}, "elige", choose(MIXED))
    print(f"\nMonedas {ROW}. Ventaja de MAX")
    print(f"{'planea para un rival':22}" + "".join(f"{'contra ' + name:>18}" for name in RIVALS))
    for model, low in RIVALS.items():
        options = ends(ROW, low)
        first = max(options, key=options.get)
        print(f"{model:22}" + "".join(f"{str(outcome(ROW, low, actual)):>18}" for actual in RIVALS.values()) + f"   empieza por la {first}")
