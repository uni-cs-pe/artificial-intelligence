# Proyecto yanapay

Un solo proyecto que crece durante el semestre: **`yanapay`** (en quechua, *ayudar*), un agente que
ayuda a responder a un sismo en una ciudad. Encuentra rutas entre calles bloqueadas, reparte
brigadas, ubica a una persona con señales ruidosas y decide por dónde avanzar cuando las réplicas
cambian el camino.

> **El mapa es real; el sismo, no.** Las calles y los lugares de Pisco vienen de OpenStreetMap
> (© sus colaboradores, licencia ODbL; ver [los datos](mundo/data/README.md)). Los daños, las emergencias
> y las señales salen de una semilla y no representan lo que ocurrió en 2007. El proyecto enseña los
> métodos; no es una herramienta para una emergencia real.

| # | Entrega | Lo que agrega | Publicado | Entrega |
|---|---|---|---|---|
| [P0](p0-reconocimiento/README.md) | Reconocimiento | Python, el simulador y qué zonas quedaron aisladas | Sem. 1 | Sem. 2 |
| [P1](p1-rutas/README.md) | Rutas | Costo uniforme y A* sobre la ciudad dañada | Sem. 2 | Sem. 4 |
| [P2](p2-brigadas/README.md) | Brigadas | Asignar emergencias con restricciones y mejorar el plan con búsqueda local | Sem. 4 | Sem. 6 |
| [P3](p3-localizacion/README.md) | Localización | Ubicar a una persona con señales ruidosas: filtrado y Viterbi | Sem. 9 | Sem. 12 |
| [P4](p4-decisiones/README.md) | Decisiones | Avanzar bajo réplicas: iteración de valores y Q-learning | Sem. 12 | Sem. 14 |
| [P5](p5-agente/README.md) | El agente completo | Unir las piezas, compararlo con una línea base y auditarlo | Sem. 14 | Sem. 16 |

## Dos paquetes

- **`mundo`** es el simulador. Lo da el curso y **no se modifica**: las pruebas usan el original.
- **`yanapay`** es el suyo. Crece en cada entrega.

| En `mundo` | Qué es |
|---|---|
| `City` | La ciudad: esquinas con posición en metros y calles con su tiempo en segundos. Algunas calles son de un solo sentido y las bloqueadas no aparecen |
| `load_pisco()` | Pisco y San Andrés, con sus calles y lugares reales: 2236 esquinas, hospitales, bomberos, comisarías y colegios |
| `shake(city, seed, damage)` | La misma ciudad después de un sismo simulado: calles bloqueadas y otras más lentas |
| `generate_city(seed, rows, cols, damage)` | Una ciudad inventada y pequeña, siempre la misma para la misma semilla. Sirve para probar |
| `mundo.draw.draw_city` | Dibuja la ciudad en un archivo, con una ruta o esquinas marcadas |
| `Incident`, `Brigade`, `Scenario` | Las emergencias, con lo que piden y su plazo; las brigadas, con lo que saben hacer |
| `SignalModel`, `simulate_track` | El modelo de las señales de un celular y un recorrido simulado |
| `Patrol` | El problema de decisión de P4: estados, acciones, transiciones y recompensas |

Una garantía importa en P1: ninguna calle se recorre más rápido que `MAX_SPEED`, así que la
distancia recta entre `MAX_SPEED` nunca sobreestima el tiempo.

## Reglas

- **Cada entrega sigue pasando las pruebas de las anteriores.**
- **Las pruebas de una entrega no dependen de otra**, salvo `respond` en P5, que une las piezas. Cada función recibe como argumento lo que
  necesita; por ejemplo, la asignación de brigadas recibe una matriz de tiempos ya calculada. Un
  error en P1 no les quita P2.
- **Solo Python, NumPy y matplotlib.** Los algoritmos se escriben completos.
- **Las pruebas públicas** comprueban propiedades: que la ruta existe y es la más corta, que el
  plan cumple las restricciones, que las probabilidades suman 1. Las privadas repiten lo mismo con
  otras semillas y casos límite.
- **Lo aleatorio recibe una semilla** y da siempre el mismo resultado con la misma semilla.
- Cada entrega lleva un `README.md` breve: qué hicieron, qué midieron, qué falla y qué herramientas
  usaron.
- Se entrega con un tag de git `pN` en su repositorio.

## Su repositorio

```text
ia/                        su copia del repositorio del curso
├── env/  projects/  ...
└── proyecto/              su repositorio del proyecto (otro repositorio de git)
    ├── mundo/             el simulador, copiado con P0
    ├── yanapay/           su agente
    ├── tests/             las pruebas públicas y las suyas
    └── README.md
```

Para trabajar, abran el contenedor desde la raíz del repositorio del curso:

```sh
bash env/run.sh
cd proyecto
make test
```
