"""¿Cuándo vale la pena avisar? De la creencia del filtro a una decisión."""

# Utilidad de cada resultado, en miles de soles: (si falla, si está bien).
SEND = (-4.0, -3.0)   # mandar a la cuadrilla
WAIT = (-12.0, 0.0)   # esperar otra lectura
BELIEFS = [("después de mucha calma", 0.0492), ("una lectura baja", 0.5210),
           ("dos bajas seguidas", 0.8587), ("tres bajas seguidas", 0.9426)]


def expected(option: tuple[float, float], p: float) -> float:
    """Utilidad esperada si la bomba falla con probabilidad p."""
    return p * option[0] + (1 - p) * option[1]


def threshold(false_alarm: float, missed: float) -> float:
    """Desde qué P(falla) conviene avisar. Los dos argumentos son lo que se pierde al equivocarse."""
    return false_alarm / (false_alarm + missed)


if __name__ == "__main__":
    limit = threshold(WAIT[1] - SEND[1], SEND[0] - WAIT[0])
    print(f"Se avisa desde P(falla) = {limit:.3f}")
    print(f"{'':24} P(falla)  avisar  esperar  decisión")
    for name, p in BELIEFS:
        send, wait = expected(SEND, p), expected(WAIT, p)
        print(f"{name:24} {p:8.4f} {send:7.2f} {wait:8.2f}  {'avisar' if send > wait else 'esperar'}")
    for false_alarm in (3, 20, 72):
        print(f"Si un viaje en vano cuesta {false_alarm:2}, se avisa desde {threshold(false_alarm, 8):.3f}")
