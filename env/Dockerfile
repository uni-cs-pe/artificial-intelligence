# Entorno del curso de Inteligencia Artificial: Python 3.14 con NumPy,
# matplotlib y pytest, en las versiones exactas de env/uv.lock.
# Imagen nativa (amd64 o arm64): funciona igual en Linux, Windows (WSL2),
# macOS, incluido Apple Silicon, y GitHub Codespaces, sin emulación.
FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

# Los paquetes se instalan en una etapa aparte: uv no queda en la imagen final.
FROM python:3.14-slim-trixie AS paquetes
COPY --from=uv /uv /usr/local/bin/
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON=/usr/local/bin/python3 \
    UV_PYTHON_DOWNLOADS=never \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy
COPY env/pyproject.toml env/uv.lock /opt/env/
# --frozen usa uv.lock tal cual: si no coincide con pyproject.toml, falla en
# vez de resolver otras versiones.
RUN cd /opt/env && uv sync --frozen --no-cache

FROM python:3.14-slim-trixie
RUN apt-get update && apt-get install -y --no-install-recommends \
        make git ca-certificates nano less \
    && rm -rf /var/lib/apt/lists/*
COPY --from=paquetes /opt/venv /opt/venv

# El entorno virtual queda primero en el PATH: python y pytest son los del curso.
# Sin pantalla, matplotlib dibuja en memoria y los programas guardan un PNG.
# La caché de fuentes se arma una sola vez aquí y la pueden leer todos.
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=agg \
    MPLCONFIGDIR=/opt/mplconfig
RUN mkdir -p /opt/mplconfig && python -c "import numpy, pytest, matplotlib.pyplot" \
    && chmod -R a+rwX /opt/mplconfig

# En Linux y WSL2 los repositorios montados pertenecen a otro usuario; sin esto,
# git los rechaza por "dubious ownership".
RUN git config --system --add safe.directory '*'

WORKDIR /work
CMD ["bash"]
