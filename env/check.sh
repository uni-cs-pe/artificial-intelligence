#!/usr/bin/env bash
# Comprueba que el entorno del curso funciona. Todas las líneas deben decir "ok".
set -u

if [ ! -f /.dockerenv ] && [ ! -f /run/.containerenv ] && [ -z "${CODESPACES:-}" ]; then
    echo "Están fuera del entorno del curso: esta es la terminal de su computadora."
    echo "Abran primero el entorno con   bash env/run.sh   y, ya dentro, repitan   env/check.sh"
    exit 1
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
status=0

check() {
    local name="$1"; shift
    if "$@" >"$tmp/out" 2>&1; then
        echo "ok    $name"
    else
        echo "FALLA $name"; sed 's/^/      /' "$tmp/out"; status=1
    fi
}

printf 'def test_suma():\n    assert 1 + 1 == 2\n' >"$tmp/test_suma.py"

check "Python 3.14"      python -c 'import sys; assert sys.version_info[:2] == (3, 14)'
check "NumPy"            python -c 'import numpy as np; assert (np.eye(2) @ np.ones(2)).sum() == 2'
check "matplotlib"       python -c "import matplotlib.pyplot as p; p.plot([1, 2]); p.savefig('$tmp/a.png')"
check "pytest"           pytest -q -p no:cacheprovider "$tmp"
check "make y git"       sh -c 'make --version && git --version'
exit $status
