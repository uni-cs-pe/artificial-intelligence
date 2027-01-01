# El mapa de Pisco

`pisco.json` contiene las calles y algunos lugares de Pisco y San Andrés (Ica), tomados de
**OpenStreetMap** el 31 de diciembre de 2026.

> © colaboradores de OpenStreetMap. Los datos están disponibles bajo la licencia
> [Open Database License (ODbL)](https://www.openstreetmap.org/copyright). `pisco.json` es una base
> de datos derivada y se distribuye con la misma licencia.

**Qué es real:** el trazado de las calles, su largo, los sentidos registrados en el mapa y la
ubicación de hospitales, centros de salud, bomberos, comisarías, colegios, mercados y parques.

**Qué es un supuesto del curso:** la velocidad (50 km/h en avenidas y 30 km/h en calles).

**Qué es simulado:** todos los daños, las emergencias y las señales. No representan lo que ocurrió
en el sismo de 2007 ni predicen lo que pasaría en otro.

El mapa lo mantienen voluntarios: puede tener errores y calles que faltan. `preparar.py` lo
construye a partir de una descarga de Overpass, con la consulta escrita en el mismo archivo.
