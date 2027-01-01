# Makefile del proyecto yanapay. Se usa dentro del contenedor del curso, desde la
# raíz del repositorio del proyecto.
#
#   make test     las pruebas de tests/: públicas de todas las entregas y suyas
#   make report   el reconocimiento de Pisco; escribe mapa.png
#   make clean    borra lo generado
#
# YANAPAY_SEED cambia las ciudades de las pruebas: YANAPAY_SEED=7 make test.
SEED ?= 56

.PHONY: test report clean

test:
	pytest -q

report:
	python report.py $(SEED)

clean:
	rm -rf .pytest_cache mapa.png
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
