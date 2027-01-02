# Semana 7: lógica y planificación. Se usa dentro del contenedor del curso.
#
#   make run      corre los programas que citan los apuntes
#   make test     corre las pruebas; las del laboratorio revisan solution/ si
#                 existe y, si no, lab/
#   make lab      corre la comparación del laboratorio
#   make worth    compara el trabajo total de las heurísticas (menos de un minuto)
#   make figdata  escribe los datos de las figuras
#   make clean    borra lo generado
export PYTHONPATH := .:../../projects

SCRIPTS = bridge.py small_sat.py random_sat.py deliveries.py city_plan.py by_hand.py naming.py parity.py learning.py \
          horn.py crates.py relaxed.py mistakes.py solved.py

.PHONY: run test lab worth figdata clean

run:
	@for s in $(SCRIPTS); do echo "== python $$s"; python $$s || exit 1; done

test: run
	pytest -q -p no:cacheprovider

lab:
	python lab/explore.py

worth:
	python worth.py

figdata:
	python figdata.py
	python figdata_notes.py

clean:
	rm -rf __pycache__ lab/__pycache__ solution/__pycache__ build
