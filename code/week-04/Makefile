# Semana 4: búsqueda local. Se usa dentro del contenedor del curso.
#
#   make run      corre los programas que citan los apuntes
#   make test     corre las pruebas; las del laboratorio revisan solution/ si
#                 existe y, si no, lab/
#   make lab      compara los métodos del laboratorio y dibuja un recorrido
#   make figdata  escribe los datos de las figuras
#   make clean    borra lo generado
export PYTHONPATH := ../../projects

SCRIPTS = landscape.py queens.py camps.py stuck.py ridge.py one_camp.py tours.py repair.py cooling.py \
          worsening.py generation.py blocks.py luck.py solved.py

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
