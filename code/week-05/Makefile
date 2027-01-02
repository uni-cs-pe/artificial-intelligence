# Semana 5: juegos con adversario. Se usa dentro del contenedor del curso.
#
#   make run      corre los programas que citan los apuntes
#   make test     corre las pruebas; las del laboratorio revisan solution/ si
#                 existe y, si no, lab/
#   make lab      mide las mejoras del laboratorio
#   make figdata  escribe los datos de las figuras
#   make clean    borra lo generado
export PYTHONPATH := ../../projects

SCRIPTS = trees.py tictactoe.py growth.py horizon.py depth.py piles.py windows.py delay.py rematch.py decisions.py \
          clock.py transpositions.py coins.py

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
