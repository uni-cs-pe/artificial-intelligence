"""La red del edificio de la semana 9. Números inventados."""

from network import Network

T, F = True, False

GAS = Network(
    {"replica": (), "rotura": ("replica",), "fuga": ("rotura",), "alarma": ("fuga", "replica"),
     "llamada": ("fuga",)},
    {
        "replica": {(): 0.1},
        "rotura": {(T,): 0.3, (F,): 0.02},
        "fuga": {(T,): 0.6, (F,): 0.01},
        "alarma": {(T, T): 0.98, (T, F): 0.95, (F, T): 0.4, (F, F): 0.02},
        "llamada": {(T,): 0.7, (F,): 0.05},
    },
)
SEEN = {"alarma": T, "llamada": T}
