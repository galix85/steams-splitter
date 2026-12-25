"""Mide tiempo, calidad (SDR) y sangrado (SIR) con pistas de referencia conocidas.

    uv run --with imageio-ffmpeg python scripts/medir.py --musdb carpeta/con/stems.mp4
    uv run python scripts/medir.py

- SDR: cuánto se parece el stem estimado al original (dB, más es mejor).
- SIR: cuánta señal propia hay frente a la de otras pistas (dB, más es menos sangrado).
  Se calcula proyectando cada estimación sobre las referencias con una ganancia por
  pista: es una aproximación sencilla, no comparable con las cifras de museval.

Con --musdb se usan los fragmentos de 7 s de MUSDB18 (solo para medir en local; no
se redistribuyen). Sin él, se mide la batería sintética de audio_sintetico.py.
"""

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from audio_sintetico import escribir  # noqa: E402

from separador import audio, bateria, bateria_dsp, demezcla, dispositivo  # noqa: E402

SILENCIO = 1e-6  # potencia media: por debajo de -60 dBFS no hay nada que medir


def sdr(referencia, estimada):
    return 10 * np.log10(np.sum(referencia**2) / (np.sum((referencia - estimada) ** 2) + 1e-12))


def sir(referencias, objetivo, estimada):
    nombres = list(referencias)
    a = np.stack([referencias[n].ravel() for n in nombres], 1).astype(np.float64)
    ganancias = np.linalg.lstsq(a, estimada.ravel().astype(np.float64), rcond=None)[0]
    partes = a * ganancias
    i = nombres.index(objetivo)
    propia = np.sum(partes[:, i] ** 2)
    ajena = np.sum((partes.sum(1) - partes[:, i]) ** 2)
    return 10 * np.log10((propia + 1e-12) / (ajena + 1e-12))


def medir(referencias, estimadas, resultados):
    for nombre, ref in referencias.items():
        if np.mean(ref**2) < SILENCIO:
            continue
        resultados.setdefault(nombre, []).append(
            (sdr(ref, estimadas[nombre]), sir(referencias, nombre, estimadas[nombre])))


def tabla(titulo, filas_por_variante):
    print(f"\n### {titulo}\n")
    variantes = list(filas_por_variante)
    print("| Pista | " + " | ".join(f"SDR {v} | SIR {v}" for v in variantes) + " |")
    print("|---" * (1 + 2 * len(variantes)) + "|")
    for pista in filas_por_variante[variantes[0]]:
        celdas = []
        for v in variantes:
            d, i = np.median(np.array(filas_por_variante[v][pista]), axis=0)
            celdas += [f"{d:.1f}", f"{i:.1f}"]
        print(f"| {pista} | " + " | ".join(celdas) + " |")


def leer_stems(ruta, ffmpeg, temporal):
    """MUSDB: pistas 1-4 del mp4 = batería, bajo, otros, voz."""
    salida = {}
    for indice, nombre in enumerate(("bateria", "bajo", "otros", "voz"), start=1):
        wav = temporal / f"{nombre}.wav"
        subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-i", ruta, "-map", f"0:{indice}",
                        "-c:a", "pcm_f32le", wav], check=True)
        salida[nombre] = audio.cargar(wav).numpy()
    return salida


def medir_musdb(carpeta, equipo):
    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    canciones = sorted(Path(carpeta).glob("*.stem.mp4"))
    total = {}
    for nombre_modelo in demezcla.MODELOS:
        modelo = demezcla.cargar_modelo(nombre_modelo)
        resultados, segundos, inicio = {}, 0.0, time.perf_counter()
        for cancion in canciones:
            with tempfile.TemporaryDirectory() as t:
                refs = leer_stems(cancion, ffmpeg, Path(t))
            mezcla = torch.from_numpy(sum(refs.values()))
            est = {k: v.numpy() for k, v in
                   demezcla.separar(modelo, mezcla, equipo).items()}
            # MUSDB no separa guitarra ni piano: en sus referencias van dentro de "otros"
            for extra in ("guitarra", "piano"):
                if extra in est:
                    est["otros"] = est["otros"] + est.pop(extra)
            medir(refs, est, resultados)
            segundos += mezcla.shape[1] / audio.FRECUENCIA
        print(f"\n{nombre_modelo}: {len(canciones)} fragmentos, {segundos:.0f} s de audio en "
              f"{time.perf_counter() - inicio:.0f} s ({equipo})")
        total[nombre_modelo] = resultados
    tabla("MUSDB18, 7 s por canción (mediana, dB)", total)


def medir_bateria(equipo):
    with tempfile.TemporaryDirectory() as t:
        carpeta = Path(t)
        escribir(carpeta)
        refs = {p.stem: audio.cargar(p).numpy() for p in sorted((carpeta / "piezas").iterdir())}
        solo = audio.cargar(carpeta / "stems" / "bateria.wav")
        mezcla = audio.cargar(carpeta / "mezcla.wav")

    motor = bateria.cargar_modelo(equipo)
    stem = demezcla.separar(demezcla.cargar_modelo(demezcla.MODELO_POR_DEFECTO),
                            mezcla, equipo)["bateria"]
    # la opción B no distingue ride de crash: se comparan los dos métodos con "platos"
    def juntar_platos(piezas):
        if "ride" in piezas:
            piezas["platos"] = piezas.pop("ride") + piezas.pop("crash")
        return piezas

    refs = juntar_platos(refs)
    metodos = {"drumsep": lambda x: bateria.separar(motor, x), "dsp": bateria_dsp.separar}
    for variante, entrada in (("fase 2 sola", solo), ("fases 1+2", stem)):
        total = {}
        for metodo, separar in metodos.items():
            inicio = time.perf_counter()
            est = juntar_platos({k: v.numpy() for k, v in separar(entrada).items()})
            print(f"{metodo}, {variante}: {time.perf_counter() - inicio:.1f} s")
            total[metodo] = {}
            medir(refs, est, total[metodo])
        tabla(f"Batería sintética, 30 s, {variante} (dB)", total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--musdb", type=Path)
    parser.add_argument("--dispositivo", default="auto")
    args = parser.parse_args()
    equipo = dispositivo.elegir(args.dispositivo)
    if args.musdb:
        medir_musdb(args.musdb, equipo)
    else:
        medir_bateria(equipo)
