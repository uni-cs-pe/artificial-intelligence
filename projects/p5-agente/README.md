# P5 · El agente completo

**Publicado:** semana 14 · **Entrega:** semana 16

Tienen las piezas: rutas, brigadas, localización y decisiones. En esta entrega las unen en un agente, comprueban si
de verdad es mejor que algo simple y **buscan a quién atiende peor**. Usa todo el curso.

## Agregarla a su repositorio

```sh
cp projects/p5-agente/yanapay/agent.py proyecto/yanapay/
cp projects/p5-agente/tests/test_p5_agent.py proyecto/tests/
cp projects/p5-agente/evaluation.py projects/p5-agente/run_days.py proyecto/
```

`evaluation.py` lo da el curso y no se cambia. Trae:

- `Response`: para cada brigada, sus paradas (`Stop`), con la emergencia y las esquinas por las que se llega.
- `evaluate(scenario, response)`: sigue las rutas calle por calle y devuelve a qué segundo se llegó a cada emergencia.
  Si la respuesta es imposible, lanza `ValueError`.
- `baseline(scenario)`: la **línea base**. Cada brigada va a la emergencia más cercana en línea recta, por el camino
  con menos cuadras. Es lo que haría alguien con un mapa y sin planificar.

## Qué tienen que escribir en `yanapay/agent.py`

| Función | Qué hace |
|---|---|
| `respond(scenario, seed)` | La respuesta completa. Usa sus rutas de P1 y su plan de P2 |
| `why_not(scenario, outcome, incident)` | Por qué no se atendió una emergencia: `aislada`, `habilidad`, `plazo` o `prioridad` |
| `share_by_group(days, group_of)` | Qué parte de las personas de cada grupo recibió ayuda, juntando varios días |
| `mean_interval(differences, seed)` | Un intervalo para el promedio, por bootstrap |

Esta es la única entrega que depende de las anteriores, y solo en `respond`.

**Bootstrap.** Tienen $n$ diferencias, una por día. Saquen $n$ de ellas al azar **con reemplazo** y calculen el promedio.
Repitan 2000 veces. Para un nivel de 95 %, el intervalo va del percentil 2,5 al 97,5 de esos promedios. Si no
contiene al 0, la ventaja difícilmente se debe solo a los días que tocaron.

## La extensión

Elijan **una** y muestren con números si ayuda:

- **Buscar a quien se mueve.** Una de las emergencias es una persona cuya esquina no se conoce: solo llegan señales.
  Usen P3 para decidir a dónde ir.
- **Réplicas en el camino.** Durante el viaje la brigada puede desviarse, como en `Patrol`. Usen P4 en el último tramo o
  replanifiquen al desviarse.
- **Otro reparto.** Cambien el valor de P2 para reducir la peor diferencia que hayan encontrado, y midan cuánto cuesta en
  el total.

## Qué se entrega

El tag `p5`, con `make test` en verde, el `README.md` final y una presentación en la semana 16. El informe responde:

1. **¿Sirve?** Personas atendidas contra la línea base en al menos 30 días simulados, con el intervalo de la
   diferencia. Comparen los dos agentes en los **mismos** días.
2. **¿A quién atiende peor?** Midan al menos tres maneras de agrupar: distancia a las bases, tipo de ayuda y una
   que propongan ustedes. ¿La diferencia ya existía en la línea base o la creó el agente?
3. **¿Por qué?** El conteo de `why_not`. ¿Qué cambiaría más el resultado: mejores algoritmos, otra brigada o despejar
   calles? Prueben una de las tres.
4. **¿Dónde falla?** Un caso concreto en que el agente decide mal, y la causa.
5. **¿Qué no se puede concluir?** El mapa es real; los daños, las emergencias y las velocidades, no. Escriban qué
   haría falta antes de usar algo así, quién debería supervisarlo y quién respondería por un error.
6. Qué herramientas usaron, para qué, y qué hizo cada integrante.

## Errores frecuentes

- Probar la línea base con unos días y el agente con otros.
- Ajustar el agente mirando los mismos días con los que después se presenta el resultado. Separen semillas para
  ajustar y semillas para informar.
- Contar emergencias donde la pregunta es por personas.
