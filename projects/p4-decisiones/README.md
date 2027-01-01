# P4 · Decisiones

**Publicado:** semana 12 · **Entrega:** semana 14

Hasta ahora una ruta era una lista de esquinas. Pero las réplicas siguen: la brigada quiere doblar a la derecha y
termina en otra calle. Una lista fija ya no sirve; hace falta saber **qué hacer en cada esquina**. En esta entrega
`yanapay` calcula esa política cuando conoce las probabilidades, y la aprende cuando no. Cubre las semanas 12 y 13.

## Agregarla a su repositorio

```sh
cp projects/p4-decisiones/yanapay/decide.py proyecto/yanapay/
cp projects/p4-decisiones/tests/test_p4_decide.py proyecto/tests/
cp projects/p4-decisiones/learn.py proyecto/
```

## El problema

`Patrol` es un MDP sobre la ciudad. El estado es la esquina y la acción, la vecina a la que se quiere ir. Con
probabilidad `slip` una réplica desvía a la brigada a otra vecina. Se paga el tiempo recorrido en minutos, se gana
`prize` al llegar a la meta y se pierde `penalty` al entrar a una esquina de `danger`.

- `mdp.actions(s)`: las acciones; vacía en la meta y en una esquina sin salida.
- `mdp.transitions(s, a)`: lista de (probabilidad, estado siguiente, recompensa). Es **el modelo**.
- `mdp.step(s, a, rng)`: actúa una vez y devuelve (estado siguiente, recompensa, ¿terminó?). Es **la experiencia**.

## Qué tienen que escribir en `yanapay/decide.py`

| Función | Qué hace |
|---|---|
| `q_value(mdp, values, state, action)` | $\sum_{s'} P(s' \mid s, a)\,[R(s, a, s') + \gamma V(s')]$ |
| `value_iteration(mdp, tolerance)` | $V^*$, con un error menor que la tolerancia entre dos pasos |
| `greedy_policy(mdp, values)` | La mejor acción de cada estado |
| `policy_value(mdp, policy)` | $V^\pi$ exacto, con `np.linalg.solve` |
| `q_learning(mdp, episodes, seed)` | Un diccionario $(s, a) \to Q(s, a)$, aprendido solo con `step` |

`q_learning` **no puede mirar el modelo**: las pruebas le pasan un objeto que no tiene `transitions` ni `reward`. Ustedes
eligen cómo explorar y cómo baja la tasa de aprendizaje $\eta$. La política aprendida debe quedar, en promedio, a menos
de 1 punto del valor óptimo.

## Probar

```sh
make test
python learn.py        # cuánto falta para el óptimo según los episodios
```

## Qué se entrega

El tag `p4`, con `make test` en verde y una sección *Decisiones* en su `README.md`:

1. Una curva de `learn.py` con al menos dos maneras de explorar y 5 semillas por punto. ¿Cuál conviene con pocos
   episodios?
2. Un caso en que la política óptima dé un rodeo. ¿Desde qué valor de `penalty` lo hace? ¿Y qué pasa con `slip`?
3. Una política contra el plan de P1: sigan la ruta más rápida, recalculando cada vez que haya un desvío, y comparen
   con la política óptima en 200 viajes simulados.
4. `prize` y `penalty` los pusimos nosotros. Cambien uno hasta que el agente haga algo que ustedes no aceptarían, y
   expliquen por qué lo hizo.
5. Qué herramientas usaron y para qué.

## Errores frecuentes

- Sumar el valor futuro de la meta al terminar el episodio. Después de la meta no hay nada: el futuro vale 0.
- Usar en Q-learning el valor de la acción que se tomó después y no el de la mejor. Eso es otro algoritmo, SARSA.
- Explorar siempre desde la misma esquina. Las que casi no se visitan quedan sin aprender.
