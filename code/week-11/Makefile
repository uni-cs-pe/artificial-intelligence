# Semana 11: modelos ocultos de Markov. Se usa dentro del contenedor del curso.
#
#   make run      corre los programas que citan los apuntes
#   make test     corre las pruebas; las del laboratorio revisan solution/ si
#                 existe y, si no, lab/
#   make lab      corre la comparación del laboratorio
#   make figdata  escribe los datos de las figuras
#   make clean    borra lo generado
export PYTHONPATH := .:../../projects

SCRIPTS = chain.py pump.py corridor.py flow.py heading.py histories.py river.py frozen.py backward.py stuck.py \
          weights.py ancestors.py solved.py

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
