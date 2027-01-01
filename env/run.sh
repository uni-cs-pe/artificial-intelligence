#!/usr/bin/env bash
# Descarga o construye (si hace falta) y abre una shell en el contenedor del
# curso, con el directorio actual montado en /work.
#
#   run.sh               abre una shell (si el contenedor ya está abierto en
#                        otra terminal, abre una segunda shell en el mismo)
#   run.sh make test     ejecuta un comando dentro del contenedor
#   run.sh --rebuild     reconstruye la imagen
set -euo pipefail

IMAGE=ia
NAME=ia
HERE="$(cd "$(dirname "$0")" && pwd)"

# Descarga la imagen ya construida. Si no se puede, se construye aquí con el Dockerfile.
# El número es la versión: sube cuando cambia el Dockerfile.
PUBLISHED=ghcr.io/uni-cs-pe
fetch() {
    echo "Descargando la imagen del curso..." >&2
    docker pull "$PUBLISHED/$IMAGE:1" 2>/dev/null && docker tag "$PUBLISHED/$IMAGE:1" "$IMAGE" || {
        echo "No se pudo descargar. Se construye en esta computadora: tarda unos minutos." >&2
        return 1
    }
}

build() {
    docker build -t "$IMAGE" -f "$HERE/Dockerfile" "$HERE/.."
}

if [ "${1:-}" = "--rebuild" ]; then
    build
    shift
elif ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    fetch || build
fi

[ $# -eq 0 ] && set -- bash
TTY=-i; [ -t 0 ] && TTY=-it

# Si el contenedor ya corre (otra terminal), se entra al mismo.
if [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" = "true" ]; then
    MOUNT="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/work"}}{{.Source}}{{end}}{{end}}' "$NAME")"
    case "$PWD/" in
        "$MOUNT"/*) WD="/work${PWD#"$MOUNT"}" ;;
        *) echo "Aviso: el contenedor abierto monta $MOUNT; aquí /work es esa carpeta." >&2; WD=/work ;;
    esac
    exec docker exec $TTY -w "$WD" "$NAME" "$@"
fi

ARGS=(--rm $TTY --name "$NAME" -v "$PWD":/work -w /work)

# En Linux (también WSL2) los archivos que crea el contenedor quedarían a nombre
# de root: se corre con el usuario de la laptop. HOME apunta a /tmp porque ese
# usuario no existe en la imagen. En macOS Docker Desktop ya lo resuelve.
if [ "$(uname -s)" = Linux ]; then
    ARGS+=(--user "$(id -u):$(id -g)" -e HOME=/tmp)
fi

exec docker run "${ARGS[@]}" "$IMAGE" "$@"
