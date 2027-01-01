# P1 · Rutas

**Publicado:** semana 2 · **Entrega:** semana 4

Ya saben qué zonas quedaron aisladas. Ahora `yanapay` tiene que decir **por dónde ir** a las demás, y hacerlo
rápido: en P2 va a pedir cientos de rutas. Cubre las semanas 1 y 2.

## Agregarla a su repositorio

Desde la raíz del repositorio del curso:

```sh
cp projects/p1-rutas/yanapay/routes.py proyecto/yanapay/
cp projects/p1-rutas/tests/test_p1_routes.py proyecto/tests/
cp projects/p1-rutas/compare_routes.py proyecto/
```

Las pruebas de P0 tienen que seguir pasando.

## Qué tienen que escribir en `yanapay/routes.py`

Una ruta es un `Route`, que viene completo: la tupla `nodes` con las esquinas, incluidas la primera y la última;
`time`, sus segundos; y `expanded`, cuántas esquinas se expandieron para encontrarla, contando la meta. Si no hay
ruta, las funciones devuelven `None`.

| Función | Qué hace |
|---|---|
| `uniform_cost(city, start, goal)` | La ruta más rápida, con costo uniforme |
| `straight_line(city, goal)` | Devuelve **una función** $h$: los segundos en línea recta desde una esquina hasta `goal`, a `MAX_SPEED` |
| `astar(city, start, goal, h=None)` | La ruta más rápida, con A*. Sin `h`, usa `straight_line` |
| `nearest(city, start, goals)` | La ruta a la meta que quede más cerca **en tiempo**, entre varias |
| `time_matrix(city, sources, targets)` | Los segundos de cada origen a cada destino, en un arreglo de NumPy; `inf` si no se llega |

Tres cosas para pensar antes de programar:

- **`astar` recibe cualquier heurística admisible**, también una que no sea consistente. Entonces una esquina ya
  expandida puede mejorar y hay que volver a expandirla.
- **`nearest` no necesita una búsqueda por meta.** Con costo uniforme basta una. Si quieren usar A*, ¿qué
  heurística es admisible cuando hay varias metas?
- **`time_matrix` se resuelve con una búsqueda por origen**, no una por cada par. Con 60 puntos, son 60 búsquedas
  en lugar de 3600.

`uniform_cost` y `astar` se parecen mucho. Escriban la búsqueda una sola vez.

## Probar

```sh
make test                  # todas las pruebas, también las de P0
python compare_routes.py   # costo uniforme y A* en 200 viajes por Pisco
```

## Qué se entrega

El tag `p1`, con `make test` en verde y una sección *Rutas* en su `README.md`:

1. Una tabla con las esquinas expandidas por costo uniforme y por A* en los 200 viajes: mediana, y mejor y peor caso.
   ¿En qué viajes ayuda menos la heurística? Muestren uno en un mapa.
2. ¿Por qué se divide entre la velocidad máxima y no entre la velocidad promedio? Prueben con la promedio y digan
   cuántas de las 200 rutas dejan de ser óptimas y cuánto empeoran.
3. Demuestren, en pocas líneas, que `straight_line` es consistente.
4. Qué herramientas usaron y para qué.

## Errores frecuentes

- Calcular $h$ en metros y el costo en segundos. La ruta sale, y no es la mejor.
- Guardar "ya expandida" y no volver a mirar esa esquina. Con `straight_line` no se nota; con otra heurística, sí.
- Comparar tiempos con `==`. Son sumas de decimales: usen `math.isclose`.
