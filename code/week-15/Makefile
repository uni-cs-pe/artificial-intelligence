# Semana 15: modelos de lenguaje y agentes. Se usa en el contenedor.
#
#   make run      corre los programas que citan los apuntes
#   make test     corre las pruebas; las del laboratorio revisan solution/ si
#                 existe y, si no, lab/
#   make lab      corre la exploración del laboratorio
#   make figdata  escribe los datos de las figuras
#   make clean    borra lo generado
export PYTHONPATH := ../../projects:.

SCRIPTS = ngram.py pieces.py vectors.py attention.py lookup.py reports.py block.py sampling.py decoding.py facts.py \
          preferences.py agent.py loop.py permissions.py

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
