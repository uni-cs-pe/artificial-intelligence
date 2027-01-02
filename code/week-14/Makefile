# Semana 14: aprender de datos y redes neuronales. Se usa en el contenedor.
#
#   make run      corre los programas que citan los apuntes
#   make test     corre las pruebas; las del laboratorio revisan solution/ si
#                 existe y, si no, lab/
#   make lab      corre la exploración del laboratorio
#   make figdata  escribe los datos de las figuras
#   make clean    borra lo generado
export PYTHONPATH := ../../projects:.

SCRIPTS = neuron.py graph.py soil.py overfit.py selection.py rare.py \
          onestep.py groups.py lines.py band.py branch.py wrong.py memory.py capacity.py \
          costs.py filters.py triangle.py baseline.py

.PHONY: run test lab figdata clean

run:
	@for s in $(SCRIPTS); do echo "== python $$s"; python $$s || exit 1; done

test: run
	pytest -q -p no:cacheprovider

lab:
	python lab/explore.py

figdata:
	python figdata.py
	python figdata_notes.py

clean:
	rm -rf __pycache__ lab/__pycache__ solution/__pycache__ build
