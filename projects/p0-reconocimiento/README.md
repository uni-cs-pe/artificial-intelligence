# P0 · Reconocimiento

**Publicado:** semana 1 · **Entrega:** semana 2

Acaba de ocurrir el sismo. Antes de mandar a nadie hay que saber **qué zonas quedaron aisladas**: a
qué esquinas no puede ir **y volver** ninguna brigada, y qué hospitales, colegios o comisarías están ahí. En esta
entrega escriben esa parte de `yanapay` y, de paso, repasan Python y conocen el simulador.

Antes de empezar, lean las [reglas del proyecto](../README.md).

## Preparar el repositorio

Desde la raíz del repositorio del curso:

```sh
mkdir proyecto
cp -r projects/p0-reconocimiento/. proyecto/
cp -r projects/mundo proyecto/
rm proyecto/README.md            # este enunciado; el README.md de su repositorio es suyo
cd proyecto && git init
```

| Archivo | Qué es | ¿Lo cambian? |
|---|---|---|
| `mundo/` | El simulador | No |
| `yanapay/recon.py` | Las cinco funciones de esta entrega | Sí |
| `report.py` | Imprime el reconocimiento de Pisco y dibuja `mapa.png` | Pueden |
| `tests/test_p0_recon.py` | Las pruebas públicas | No |
| `Makefile`, `pyproject.toml`, `.gitignore` | `make test`, `make report` y la configuración | No |

## Lo que hay que saber de `City`

```python
from mundo import load_pisco, shake

city = shake(load_pisco(), seed=56)
len(city)                        # cuántas esquinas hay; se numeran desde 0
city.neighbors(0)                # lista de (esquina, segundos) a las que se puede avanzar desde 0
city.places_of("hospital")       # lista de Place(name, kind, node)
```

Las calles bloqueadas no aparecen en `neighbors`. **Hay calles de un solo sentido**: que se pueda ir de
`a` a `b` no significa que se pueda volver.

## Qué tienen que escribir

### `reachable(city, start)`

El `set` de esquinas a las que se llega desde `start`, incluida `start`. Es una búsqueda sin meta: termina
cuando la frontera queda vacía.

### `served(city, base)`

El `set` de esquinas a las que una brigada puede ir desde `base` **y volver** a `base`. La propia base
siempre está.

Una forma lenta es llamar a `reachable` desde cada esquina. En Pisco son 2236 búsquedas. Alcanza con dos:
piensen qué se obtiene al buscar desde la base con todas las calles al revés.

### `isolated(city, bases)`

El `set` de esquinas que ninguna de las bases atiende. Con `bases` vacía, son todas.

### `zones(city, corners)`

Agrupa las esquinas de `corners` en zonas. Dos esquinas están en la misma zona si se puede ir de una a otra
por calles abiertas, **sin importar el sentido** y sin salir de `corners`. Devuelve una lista de `set`, de la
zona más grande a la más chica; a igual tamaño, primero la que tiene la esquina de menor número.

Aquí no importa el sentido porque la pregunta es otra: cuántos lugares distintos hay que ir a abrir.

### `cut_off_places(city, bases)`

La lista de `Place` que quedaron en esquinas aisladas, ordenada por tipo y, dentro del tipo, por nombre.

## Probar

Dentro del contenedor, desde `proyecto/`:

```sh
make test      # las pruebas
make report    # el reconocimiento de Pisco y mapa.png
```

## Qué se entrega

El tag `p0` en su repositorio, con `make test` en verde y un `README.md` de una página que responda:

1. Con la semilla 56 y las bases de `report.py`, ¿cuántas esquinas quedaron aisladas, en cuántas zonas y qué
   lugares están ahí?
2. Prueben otras cinco semillas. ¿Qué cambia más de una a otra? Muestren los números.
3. ¿Cuántas esquinas se pueden alcanzar desde los bomberos pero no permiten volver? Den un ejemplo y digan qué
   haría una brigada ahí.
4. Una sola calle bloqueada que se despeje puede reconectar una zona entera. ¿Cómo buscarían cuál conviene
   abrir primero? Basta con la idea.
5. Qué herramientas usaron y para qué.

## Errores frecuentes

- Marcar una esquina como vista al sacarla de la frontera y no al agregarla: con BFS el resultado es el mismo, pero
  la frontera se llena de repetidos.
- Escribir las búsquedas con funciones recursivas: Python corta la recursión cerca de las 1000 llamadas, y Pisco
  tiene más esquinas que eso.
- Modificar `bases` o `corners` dentro de la función. Quien la llamó todavía los necesita.
