# P2 · Brigadas

**Publicado:** semana 4 · **Entrega:** semana 6

Hay más emergencias que brigadas. Cada una pide un tipo de ayuda, toma un tiempo y sirve solo si se llega antes de
su plazo. En esta entrega `yanapay` decide **quién va a dónde y en qué orden**. Cubre las semanas 3 y 4.

## Agregarla a su repositorio

```sh
cp projects/p2-brigadas/yanapay/dispatch.py proyecto/yanapay/
cp projects/p2-brigadas/tests/test_p2_dispatch.py proyecto/tests/
cp projects/p2-brigadas/plan_day.py proyecto/
```

## El problema

Un `Scenario` tiene la ciudad, las emergencias y las brigadas:

- `Incident`: `node`, la esquina; `skill`, el tipo de ayuda; `people`, cuántas personas; `service`, los segundos que
  toma atenderla; `deadline`, el último segundo en que sirve **llegar**.
- `Brigade`: `base`, de donde sale en el segundo 0, y `skills`, lo que sabe atender.

Un **plan** es un diccionario: para cada brigada, la tupla de los `id` que atiende, en orden. Es **válido** si ninguna
emergencia se repite, cada brigada sabe atender las suyas y llega a todas a más tardar en su plazo. Dejar
emergencias sin atender es válido: a veces no hay otra.

Los tiempos llegan en una matriz `times` ya calculada, con los puntos en el orden de `points(scenario)`: primero las
bases y después las emergencias. Así esta entrega no depende de sus rutas de P1.

## Qué tienen que escribir en `yanapay/dispatch.py`

| Función | Qué hace |
|---|---|
| `arrivals(scenario, times, brigade, order)` | El segundo en que llega a cada emergencia: suma los viajes y las atenciones anteriores |
| `is_valid(scenario, times, plan)` | Las tres restricciones de arriba |
| `value(scenario, times, plan)` | Cuánto vale un plan válido |
| `attend_all(scenario, times, required)` | Un plan válido que atienda **todas** las de `required`, o `None` si no existe |
| `improve(scenario, times, plan, seed, steps)` | Un plan al menos tan bueno, con búsqueda local |

El valor de un plan es

$$
\sum_{i \text{ atendida}} \text{personas}_i \left(1 - \frac{\text{llegada}_i}{7200}\right).
$$

Los plazos no pasan de una hora, así que cada persona atendida suma entre 0,5 y 1: importa a cuántas se llega y
también cuán pronto. **Es una decisión, no una verdad**: en el informe les pedimos discutirla.

### `attend_all`: satisfacción de restricciones

Si existe un plan, tienen que encontrarlo; si no existe, decirlo. Backtracking alcanza, con cuidado en dos puntos:

- Una asignación parcial no es solo qué brigada, sino **en qué lugar de su orden**.
- Elijan primero la emergencia con menos opciones. Con 14 emergencias, el orden en que se prueban hace la
  diferencia entre un instante y no terminar.

Los tiempos son los de las rutas más rápidas, así que pasar por un punto intermedio nunca ahorra. Por eso, si un
orden llega a tiempo, también llega a tiempo al quitarle una emergencia: un orden parcial que ya incumple un plazo no
se arregla agregando más, y se puede descartar.

### `improve`: búsqueda local

Partan del plan recibido y muévanse entre planes válidos: agregar una emergencia, quitarla, cambiarla de brigada o de
lugar. Elijan ascenso con reinicios, recocido simulado u otro método de la semana 4. Tiene que dar siempre lo mismo
con la misma semilla, no modificar el plan que recibe, y nunca devolver uno peor. Las pruebas piden, en
promedio, 95 % del mejor plan en casos pequeños.

## Qué se entrega

El tag `p2`, con `make test` en verde y una sección *Brigadas* en su `README.md`:

1. Una comparación de al menos dos métodos de búsqueda local con el **mismo número de planes evaluados** y 20
   semillas. Muestren la dispersión, no solo el promedio.
2. Con `plan_day.py`, un día en Pisco: qué emergencias quedaron sin atender y por qué (plazo, tipo de ayuda o zona
   aislada).
3. ¿A quién perjudica la fórmula del valor? Propongan otra, muestren un caso en que cambie el plan y digan qué se
   gana y qué se pierde.
4. Qué herramientas usaron y para qué.

## Errores frecuentes

- Olvidar el tiempo de atención al calcular la llegada a la siguiente.
- Usar la matriz al revés: en calles de un solo sentido, `times[a, b]` y `times[b, a]` son distintos.
- Devolver el plan actual del recocido en lugar del mejor que se vio.
