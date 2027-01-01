"""Seguir 60 señales simuladas en Pisco: python follow.py [semilla]"""

import sys

import numpy as np

from mundo import SignalModel, load_pisco, shake, simulate_track
from mundo.draw import draw_city
from yanapay.locate import filter_track, search_area, smooth, viterbi

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 56
city, model = shake(load_pisco(), seed), SignalModel()
track = simulate_track(city, model, 60, seed)
truth = np.array(track.states)
belief = filter_track(city, model, track.signals)
guesses = {
    "antena": np.array(track.signals),
    "filtro": belief.argmax(axis=1),
    "suavizado": smooth(city, model, track.signals).argmax(axis=1),
    "Viterbi": np.array(viterbi(city, model, track.signals)),
}
for name, guess in guesses.items():
    off = np.mean([city.distance(a, b) for a, b in zip(guess.tolist(), truth.tolist())])
    print(f"{name:10} acierta {np.mean(guess == truth):4.0%} de los pasos; error medio {off:5.0f} m")
area = search_area(belief[-1])
print(f"Área de búsqueda final: {len(area)} esquinas; la persona {'está' if truth[-1] in area else 'no está'} ahí")
draw_city(city, "seguimiento.png", marks={"área de búsqueda": area, "recorrido real": truth.tolist()},
          title="Seguimiento simulado")
