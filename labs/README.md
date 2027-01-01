# Entorno de laboratorio

Todo el código del curso corre en un contenedor de Docker con Python 3.14, NumPy, matplotlib y
pytest. Es liviano: no hace falta GPU ni una laptop potente, y 1 GB de memoria libre alcanza.

## Requisitos

- **Windows:** WSL2 y Docker Desktop. Los archivos del curso van dentro de Linux (por ejemplo, en
  `~/ia`), no en `/mnt/c`, donde todo es más lento.
- **macOS:** Docker Desktop, en Intel o Apple Silicon.
- **Linux:** Docker Engine, con su usuario en el grupo `docker`.

## Primer uso

Clonen el repositorio del curso y abran el entorno desde su raíz:

```sh
git clone https://github.com/uni-cs-pe/artificial-intelligence.git ia
cd ia
bash env/run.sh          # la primera vez descarga o construye la imagen
env/check.sh             # ya dentro: todas las líneas deben decir "ok"
```

`bash env/run.sh` abre una terminal con la carpeta actual en `/work`. Editen los archivos en su
laptop, con el editor que prefieran, y córranlos en esa terminal. `exit` cierra el contenedor; los
archivos quedan en su laptop.

### Sin instalar nada: GitHub Codespaces

En la página del [repositorio](https://github.com/uni-cs-pe/artificial-intelligence), entren a
**Code → Codespaces → Create codespace**. Se abre un editor en el navegador con el mismo entorno ya
listo, así que `env/run.sh` no hace falta: corran `env/check.sh` en su terminal. Codespaces tiene un
límite de horas gratuitas al mes; detengan el codespace cuando terminen.

## Trabajar en un laboratorio

```sh
cd code/week-02
make test                # corre las pruebas de la semana
pytest lab -x            # se detiene en la primera que falla
```

El punto de partida está en `lab/`, con lo que falta marcado con `# TODO`. Los gráficos se guardan
como PNG en `build/`: ábranlos desde su laptop.

## Problemas frecuentes

| Qué pasa | Qué hacer |
|---|---|
| `Cannot connect to the Docker daemon` | Abrir Docker Desktop y esperar a que termine de iniciar |
| `permission denied` al usar Docker en Linux | `sudo usermod -aG docker $USER`, cerrar sesión y volver a entrar |
| `env/check.sh` dice que están fuera del entorno | Falta abrir el contenedor con `bash env/run.sh` |
| `ModuleNotFoundError: mundo` | Correr desde la carpeta del proyecto, con `make test` |
| El contenedor monta otra carpeta | Hay otra terminal abierta desde otro lugar: cerrarla con `exit` |
| Cambió el `Dockerfile` | `bash env/run.sh --rebuild` |
