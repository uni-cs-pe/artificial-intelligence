"""Entrenar, mirar las curvas, los errores y la capa oculta. Corre con digits.py completo."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from digits import confusion_matrix, forward, make_digits, new_net, split, train

OUT = Path("build")
rng = np.random.default_rng(14)
train_set, valid_set, test_set = split(*make_digits(3000, rng), rng)
net, train_curve, valid_curve = train(new_net(24, rng), train_set, valid_set, eta=0.3, epochs=60, batch=32, rng=rng)

print("época  entrenamiento  validación")
for epoch in (1, 2, 5, 10, 20, 40, 60):
    print(f"{epoch:5} {train_curve[epoch - 1]:14.3f} {valid_curve[epoch - 1]:11.3f}")
print("Se eligió la época", int(np.argmin(valid_curve)) + 1)

C = confusion_matrix(net, *test_set)
print(f"Accuracy en prueba: {np.trace(C) / C.sum():.3f}. Fila: el dígito; columna: lo que dijo la red")
print(C)

X, y = test_set
said = forward(net, X)[1].argmax(axis=1)
wrong = np.flatnonzero(said != y)[:2]
for i in wrong:
    print(f"Era {y[i]} y dijo {said[i]}")
    for row in X[i].reshape(8, 8):
        print("  " + "".join(" .:*#"[int(np.clip(v * 4, 0, 4))] for v in row))

OUT.mkdir(exist_ok=True)
fig, ax = plt.subplots()
ax.plot(train_curve, label="entrenamiento")
ax.plot(valid_curve, label="validación")
ax.set(xlabel="época", ylabel="pérdida")
ax.legend()
fig.savefig(OUT / "curvas.png")
fig, axes = plt.subplots(4, 6)
for k, ax in enumerate(axes.flat):
    ax.imshow(net.W[:, k].reshape(8, 8), cmap="coolwarm")
    ax.axis("off")
fig.savefig(OUT / "ocultas.png")
print("Curvas y pesos de la capa oculta en build/")

# Para pensar: ¿qué pares de dígitos se confunden, y se parecen al mirarlos?
# ¿Qué pasa con la curva de validación con 300 dibujos en lugar de 3000?
