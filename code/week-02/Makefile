# Semana 2: A* y heurísticas. Se usa dentro del contenedor del curso.
#
#   make run      corre los programas que citan los apuntes
#   make test     corre las pruebas; las del laboratorio revisan solution/ si
#                 existe y, si no, lab/
#   make lab      compara las heurísticas del laboratorio
#   make figdata  escribe los datos de las figuras
#   make clean    borra lo generado
export PYTHONPATH := ../../projects

SCRIPTS = small_graph.py reopen.py city_astar.py many_quakes.py pancakes.py astar_trace.py reopen_cost.py \
          weaker.py ties.py yesterday.py weighted.py ida_trace.py beam_trace.py solved.py

.PHONY: run test lab figdata clean

run:
	@for s in $(SCRIPTS); do echo "== python $$s"; python $$s || exit 1; done

test: run
	pytest -q -p no:cacheprovider

lab:
	python lab/explore.py

figdata:
	python figdata.py
	python figdata_depth.py

clean:
	rm -rf __pycache__ lab/__pycache__ solution/__pycache__ build
