# P3 · Localización

**Publicado:** semana 9 · **Entrega:** semana 12

Una persona pidió ayuda por celular y se está moviendo. Una antena reporta una esquina en cada paso, y muchas
veces se equivoca. En esta entrega `yanapay` estima **dónde está** y qué recorrido siguió. Cubre las semanas 9
a 11.

> **Señales y persona son simuladas.** Seguir de verdad el celular de alguien requiere un motivo legal y su
> protección como dato personal. La última pregunta del informe trata de eso.

## Agregarla a su repositorio

```sh
cp projects/p3-localizacion/yanapay/locate.py proyecto/yanapay/
cp projects/p3-localizacion/tests/test_p3_locate.py proyecto/tests/
cp projects/p3-localizacion/follow.py proyecto/
```

## El modelo

`SignalModel` describe un modelo oculto de Markov. El estado $X_t$ es la esquina verdadera; la señal $E_t$, la que
reporta la antena. `model.transition(city, a)` da $P(X_{t+1} \mid X_t = a)$ y `model.emission(city, a)` da
$P(E_t \mid X_t = a)$, como diccionarios. La esquina inicial es uniforme, y **la primera señal llega antes del
primer movimiento**.

## Qué tienen que escribir en `yanapay/locate.py`

| Función | Qué devuelve |
|---|---|
| `filter_track(city, model, signals)` | $P(X_t \mid e_{0:t})$: lo que se sabe **en ese momento**. Un arreglo con una fila por paso |
| `smooth(city, model, signals)` | $P(X_t \mid e_{0:T})$: lo que se sabe después, con todas las señales |
| `viterbi(city, model, signals)` | El recorrido completo más probable, como lista de esquinas |
| `search_area(belief, mass=0.9)` | Las esquinas donde buscar: las menos posibles que junten probabilidad `mass` |

Dos dificultades son parte de la entrega:

- **Los números se hacen muy pequeños.** El producto de 1500 probabilidades da 0 en la computadora. Normalicen en
  cada paso al filtrar y suavizar, y usen logaritmos en Viterbi.
- **Pisco tiene 2236 esquinas.** `emission` devuelve un diccionario con todas, así que llamarla en cada paso para
  cada esquina no termina. ¿Qué parte de ese diccionario es igual para todas?

## Probar

```sh
make test
python follow.py       # 60 señales en Pisco; escribe seguimiento.png
```

Las pruebas comparan con la suma sobre **todos** los recorridos posibles, en ciudades de 6 esquinas.

## Qué se entrega

El tag `p3`, con `make test` en verde y una sección *Localización* en su `README.md`:

1. Con 30 recorridos simulados, ¿qué porcentaje de los pasos acierta creerle a la antena, el filtro (su esquina más
   probable), el suavizado y Viterbi? ¿Por qué el suavizado acierta más esquinas que Viterbi, o casi igual, si Viterbi
   da el recorrido más probable?
2. ¿Con qué frecuencia la persona está de verdad dentro del área de `search_area` con 0,9? ¿Qué pasa si el modelo usa
   `hit=0.8` y las señales salieron con `hit=0.5`?
3. Un caso en que las esquinas más probables del suavizado, una por paso, formen un recorrido imposible.
4. ¿Quién debería poder usar este programa, con qué permiso y cuánto tiempo guardar los recorridos? Media página.
5. Qué herramientas usaron y para qué.

## Errores frecuentes

- Mover antes de la primera señal: todo queda corrido un paso.
- Transponer la transición. En calles de un solo sentido no da lo mismo.
- Elegir en cada paso la esquina más probable y llamarlo "el recorrido más probable".
