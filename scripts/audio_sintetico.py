"""Genera audio sintético con pistas conocidas, para probar y medir.

No suena como una grabación real: sirve para comprobar que la cadena funciona y
para comparar ejecuciones, no para juzgar la calidad musical de un modelo.

    python scripts/audio_sintetico.py salida_dir
"""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44_100


def _golpes(duracion, instantes, sonido):
    pista = np.zeros(int(duracion * SR), dtype=np.float32)
    for t in instantes:
        i = int(t * SR)
        n = min(len(sonido), len(pista) - i)
        if n > 0:
            pista[i : i + n] += sonido[:n]
    return pista


def _t(segundos):
    return np.arange(int(segundos * SR)) / SR


def _filtrar(x, bajo, alto):
    espectro = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    espectro[(f < bajo) | (f > alto)] = 0
    return np.fft.irfft(espectro, len(x))


def piezas_bateria(duracion=30.0, pulso=0.5):
    """{pieza: pista mono}. Cada pieza suena sola en su pista."""
    azar = np.random.default_rng(0)

    def ruido(seg, bajo, alto, caida):
        t = _t(seg)
        r = _filtrar(azar.standard_normal(len(t)), bajo, alto)
        return (r / np.abs(r).max() * np.exp(-t / caida)).astype(np.float32)

    def tono(seg, f0, f1, caida):
        t = _t(seg)
        f = f1 + (f0 - f1) * np.exp(-t / 0.04)
        return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / caida)).astype(np.float32)

    n = int(duracion / pulso)
    en = lambda paso, inicio, cada: [(inicio + k * cada) * pulso for k in range(paso)]
    return {
        "bombo": 0.6 * _golpes(duracion, en(n // 2, 0, 2), tono(0.4, 140, 48, 0.12)),
        "caja": 0.35 * _golpes(duracion, en(n // 2, 1, 2),
                               ruido(0.3, 900, 9000, 0.07) + tono(0.3, 260, 190, 0.08)),
        "toms": 0.35 * _golpes(duracion, en(n // 8, 7.5, 8), tono(0.5, 180, 105, 0.15)),
        "hihat": 0.15 * _golpes(duracion, en(n * 2, 0, 0.5), ruido(0.1, 7000, 16000, 0.02)),
        "ride": 0.12 * _golpes(duracion, en(n // 4, 2.5, 4),
                               ruido(1.0, 3000, 6000, 0.35) + 0.3 * tono(1.0, 3100, 3100, 0.4)),
        "crash": 0.2 * _golpes(duracion, en(n // 16, 0, 16), ruido(2.0, 3500, 14000, 0.6)),
    }


def pistas(duracion=30.0):
    """{stem: pista mono}: batería, bajo y acordes."""
    t = _t(duracion)
    bateria = sum(piezas_bateria(duracion).values())

    def secuencia(notas, por_nota, armonicos, caida):
        salida = np.zeros_like(t, dtype=np.float32)
        largo = int(por_nota * SR)
        u = _t(por_nota)
        for k in range(int(duracion / por_nota)):
            acorde = notas[k % len(notas)]
            voz = sum(a * np.sin(2 * np.pi * f * (h + 1) * u)
                      for f in acorde for h, a in enumerate(armonicos))
            envolvente = np.minimum(1, u / 0.01) * np.exp(-u / caida)
            salida[k * largo : (k + 1) * largo] = voz * envolvente / len(acorde)
        return salida

    bajo = 0.3 * secuencia([[55.0], [43.65], [65.41], [49.0]], 1.0, [1, 0.5, 0.25], 0.8)
    acordes = 0.2 * secuencia(
        [[220.0, 261.63, 329.63], [174.61, 220.0, 261.63],
         [261.63, 329.63, 392.0], [196.0, 246.94, 293.66]],
        1.0, [1, 0.4, 0.2, 0.1], 0.6)
    return {"bateria": bateria.astype(np.float32), "bajo": bajo, "otros": acordes}


def escribir(carpeta: Path, duracion=30.0):
    carpeta.mkdir(parents=True, exist_ok=True)
    for grupo, contenido in (("stems", pistas(duracion)), ("piezas", piezas_bateria(duracion))):
        (carpeta / grupo).mkdir(exist_ok=True)
        for nombre, x in contenido.items():
            sf.write(carpeta / grupo / f"{nombre}.wav", np.stack([x, x], 1), SR, subtype="FLOAT")
    mezcla = sum(pistas(duracion).values())
    sf.write(carpeta / "mezcla.wav", np.stack([mezcla, mezcla], 1), SR, subtype="FLOAT")


if __name__ == "__main__":
    escribir(Path(sys.argv[1] if len(sys.argv) > 1 else "datos/sintetico"))
