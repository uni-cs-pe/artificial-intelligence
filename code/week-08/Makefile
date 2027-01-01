# Semana 8: repaso. Tres programas con un error cada uno, en lab/repairs.py.
# Se usa dentro del contenedor del curso.
#
#   make test     corre las pruebas (sobre solution/ si existe; si no, lab/)
#   make clean    borra lo generado
.PHONY: test clean

test:
	pytest -q -p no:cacheprovider

clean:
	rm -rf __pycache__ lab/__pycache__ solution/__pycache__
