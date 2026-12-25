# Separador de stems

Herramienta gratuita y de código abierto, sin ánimo de lucro, que separa una canción
en sus partes. Se ejecuta en local, en tu ordenador: sin servidores, sin cuentas y
sin servicios de pago. Tus canciones no salen de tu equipo.

- **Fase 1:** voz, batería, bajo, guitarra, piano y otros
  ([Demucs](https://github.com/adefossez/demucs)).
- **Fase 2 (opcional):** la batería en bombo, caja, toms, hi-hat, ride y crash
  (DrumSep, mediante [mdxnet-infer](https://github.com/openmirlab/mdxnet-infer)).
  Hay una [opción B sin IA ni pesos](#batería-opción-b-sin-ia).

Entrada en **WAV, MP3 o FLAC**. Salida en WAV.

> **Antes de usarlo**, lee [Modelos y licencias](#modelos-y-licencias): el código es
> libre, pero los pesos de los modelos no tienen una licencia clara.

## Instalación

Necesitas [uv](https://docs.astral.sh/uv/) y git. No hace falta ffmpeg.

```bash
git clone https://github.com/galix85/steams-splitter.git
cd steams-splitter
uv sync
```

`uv` crea un entorno virtual propio en `.venv` con las versiones fijadas en `uv.lock`.

## Uso

```bash
uv run separar cancion.wav -o salida/
uv run separar cancion.mp3 -o salida/ --bateria
uv run separar *.flac -o salida/ --modelo htdemucs_ft
uv run separar cancion.wav -o salida/ --comparar
```

| Opción | Para qué |
|---|---|
| `-o`, `--salida` | Carpeta de salida (por defecto `salida/`) |
| `--modelo` | `htdemucs_6s` (6 stems, por defecto) o `htdemucs_ft` (4 stems) |
| `--comparar` | Ejecuta los dos modelos, cada uno en su subcarpeta |
| `--bateria` | Separa además la batería en piezas (DrumSep) |
| `--metodo-bateria dsp` | Separa la batería con la opción B, sin IA |
| `--dispositivo` | `auto` (por defecto), `cuda`, `mps` o `cpu` |
| `--pasadas` | Pasadas desplazadas de Demucs: más es algo mejor y más lento |

Resultado:

```
salida/
└── cancion/
    ├── voz.wav
    ├── bateria.wav
    ├── bajo.wav
    ├── guitarra.wav
    ├── piano.wav
    ├── otros.wav
    └── bateria/        (con --bateria)
        ├── bombo.wav  caja.wav  toms.wav
        └── hihat.wav  ride.wav  crash.wav
```

Los WAV son estéreo, 44,1 kHz, 32 bits en coma flotante. No se normaliza ningún stem
por separado, así que conservan su nivel relativo. Las entradas mono se duplican a
estéreo y otras frecuencias de muestreo se convierten a 44,1 kHz. Si vuelves a
procesar una canción, los ficheros se sobrescriben.

## Batería: opción B, sin IA

```bash
uv run separar cancion.wav -o salida/ --metodo-bateria dsp
```

Separa la batería solo con procesado de señal (factorización no negativa del
espectrograma, en `src/separador/bateria_dsp.py`). No descarga pesos de DrumSep, así
que evita su problema de licencia. La fase 1 sigue usando Demucs.

| | DrumSep (por defecto) | Opción B |
|---|---|---|
| Piezas | bombo, caja, toms, hi-hat, ride, crash | bombo, caja, toms, hi-hat, platos |
| Carpeta | `bateria/` | `bateria_dsp/` |
| 30 s de batería en un M1 | ~21 s | ~1 s |
| Calidad en audio sintético | Mucho mejor en bombo y platos | Mejor en hi-hat, peor en toms |

Las piezas de la opción B suman exactamente el stem de batería.

## Qué esperar

- El **piano** de `htdemucs_6s` sale flojo. Con `--comparar` puedes contrastarlo con
  `htdemucs_ft`, que no tiene stem de piano (queda dentro de "otros").
- `htdemucs_ft` es algo mejor en batería y bajo, y bastante más lento.
- En la **batería**, bombo y caja son las piezas más fiables en nuestras pruebas, que
  de momento son solo con audio sintético. Los platos pueden confundirse entre sí.

Cifras y método en [docs/mediciones.md](docs/mediciones.md). Como referencia, en un
Apple M1, 30 s de audio tardan unos 9 s en la fase 1 y 22 s en la batería (con CPU,
unos 11 s y 100 s).

## Equipos

Usa GPU NVIDIA (CUDA) o Apple Silicon (MPS) si las hay; si no, CPU. Solo se ha
probado en un Mac con Apple Silicon. En Windows, la versión de PyTorch que instala
este proyecto no incluye CUDA, así que usará la CPU.

## Modelos y licencias

**Este repositorio no contiene ni distribuye pesos.** Se descargan en tu equipo la
primera vez, a `~/.cache/separador` (cambiable con `SEPARADOR_CACHE`), y se comprueba
su sha256 cada vez que se cargan. **Descargarlos no te concede por sí mismo ninguna
licencia** sobre ellos.

| Modelo | Autores | Origen de la descarga | Situación de los pesos |
|---|---|---|---|
| `htdemucs_6s`, `htdemucs_ft` | Simon Rouard, Francisco Massa, Alexandre Défossez (Meta AI) | [Hugging Face de adefossez](https://huggingface.co/adefossez), en una revisión fija, ~55 MB y ~336 MB | **No clara.** La licencia MIT cubre el código; el autor ha indicado que los pesos son para investigación, y sus repositorios en Hugging Face no declaran licencia |
| `drumsep-6stem` | aufr33 y jarredou | [Release de openmirlab/mdxnet-infer](https://github.com/openmirlab/mdxnet-infer/releases/tag/weights-drumsep-v1) | **Sin licencia publicada** |

Sobre DrumSep: el alojamiento original de sus autores (`github.com/jarredou/models`)
ya no existe. Lo que se descarga es una copia republicada por un tercero, openmirlab,
que declara haberla contrastado entre dos réplicas independientes. El sha256 fijado
garantiza que el fichero no cambia, no que sea idéntico al original. Otras réplicas lo
etiquetan con licencias distintas entre sí (MIT y CC BY-NC-SA 4.0), ninguna puesta por
los autores. No des por hecho que puedes usarlo con fines comerciales.

El **código** de este proyecto es [MIT](LICENSE). Demucs y mdxnet-infer también.

## Desarrollo

```bash
uv run pytest              # pruebas rápidas, sin modelos
uv run pytest -m modelos   # con los modelos reales (descarga pesos)
```

| Ruta | Contenido |
|---|---|
| `src/separador/cli.py` | Línea de órdenes |
| `src/separador/audio.py` | Lectura y escritura |
| `src/separador/demezcla.py` | Fase 1 |
| `src/separador/bateria.py` | Fase 2 |
| `src/separador/pesos.py` | Descarga y verificación |
| `src/separador/dispositivo.py` | Elección de GPU o CPU |
| `scripts/` | Audio de prueba y mediciones |

Pendiente: interfaz gráfica.
