# Semana 1: agentes y búsqueda. Se usa dentro del contenedor del curso.
#
#   make run      corre los programas que citan los apuntes
#   make test     corre las pruebas; las del laboratorio revisan solution/ si
#                 existe y, si no, lab/
#   make lab      corre el calentamiento y la comparación del laboratorio
#   make figdata  escribe los datos de las figuras
#   make clean    borra lo generado
export PYTHONPATH := ../../projects

SCRIPTS = small_graph.py jugs.py city_search.py many_quakes.py growth.py reflex.py turns.py tree.py memory.py \
          limits.py city_depth.py solved.py

.PHONY: run test lab figdata clean

run:
	@for s in $(SCRIPTS); do echo "== python $$s"; python $$s || exit 1; done

test: run
	pytest -q -p no:cacheprovider

lab:
	python lab/warmup.py
	python lab/explore.py

figdata:
	python figdata.py
	python figdata_depth.py

clean:
	rm -rf __pycache__ lab/__pycache__ solution/__pycache__ build
