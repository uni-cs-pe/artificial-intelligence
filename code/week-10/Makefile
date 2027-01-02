# Semana 10: inferencia exacta y por muestreo. Se usa dentro del contenedor del curso.
#
#   make run      corre los programas que citan los apuntes
#   make test     corre las pruebas; las del laboratorio revisan solution/ si
#                 existe y, si no, lab/
#   make lab      corre la comparación del laboratorio
#   make figdata  escribe los datos de las figuras
#   make clean    borra lo generado
export PYTHONPATH := .:../../projects

SCRIPTS = by_hand.py growth.py sampling.py errors.py route.py landslide.py diamond.py joined.py draws.py margin.py \
          guided.py segments.py sharing.py solved.py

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
