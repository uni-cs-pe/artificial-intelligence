# Semana 3: problemas de restricciones. Se usa dentro del contenedor del curso.
#
#   make run      corre los programas que citan los apuntes
#   make test     corre las pruebas; las del laboratorio revisan solution/ si
#                 existe y, si no, lab/
#   make lab      mide las mejoras en los sudokus del laboratorio
#   make figdata  escribe los datos de las figuras
#   make clean    borra lo generado
export PYTHONPATH := ../../projects

SCRIPTS = north.py peru.py talks.py channels.py compare.py orders.py exam_day.py repeaters.py moments.py \
          groups.py hard_zone.py tree_csp.py solved.py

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
