# Semana 16: impacto social. Se usa en el contenedor. Esta semana no hay lab/: se presenta P5.
#
#   make run      corre los programas que citan los apuntes
#   make test     corre las pruebas
#   make figdata  escribe los datos de las figuras
#   make clean    borra lo generado
export PYTHONPATH := ../../projects:.

SCRIPTS = rates.py label.py tradeoff.py feedback.py small.py rule.py sample.py privacy.py explain.py meals.py report.py

.PHONY: run test figdata clean

run:
	@for s in $(SCRIPTS); do echo "== python $$s"; python $$s || exit 1; done

test: run
	pytest -q -p no:cacheprovider

figdata:
	python figdata.py
	python figdata_notes.py

clean:
	rm -rf __pycache__ build
