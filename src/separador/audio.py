"""Lectura y escritura de audio. Toda la cadena trabaja en estéreo a 44,1 kHz."""

from pathlib import Path

import julius
import numpy as np
import soundfile as sf
import torch

FRECUENCIA = 44_100
EXTENSIONES = (".wav", ".mp3", ".flac")


class ErrorDeAudio(ValueError):
    """La entrada no se puede usar."""


def cargar(ruta: Path) -> torch.Tensor:
    """Lee un WAV, MP3 o FLAC y devuelve un tensor (2, muestras) a 44,1 kHz."""
    ruta = Path(ruta)
    if not ruta.is_file():
        raise ErrorDeAudio(f"no existe el fichero: {ruta}")
    if ruta.suffix.lower() not in EXTENSIONES:
        raise ErrorDeAudio(f"formato no admitido: {ruta.name} (se admite WAV, MP3 y FLAC)")
    try:
        datos, frecuencia = sf.read(ruta, dtype="float32", always_2d=True)
    except sf.LibsndfileError as error:
        raise ErrorDeAudio(f"no se puede leer {ruta.name}: {error}") from error
    if not len(datos):
        raise ErrorDeAudio(f"{ruta.name} no contiene audio")
    if not np.isfinite(datos).all():
        raise ErrorDeAudio(f"{ruta.name} contiene valores no válidos")

    onda = torch.from_numpy(datos.T.copy())
    if onda.shape[0] == 1:
        onda = onda.repeat(2, 1)
    elif onda.shape[0] > 2:
        print(f"Aviso: {ruta.name} tiene {onda.shape[0]} canales; se usan los dos primeros")
        onda = onda[:2]
    if frecuencia != FRECUENCIA:
        onda = julius.resample_frac(onda, frecuencia, FRECUENCIA)
    return onda


def guardar(onda: torch.Tensor, ruta: Path) -> None:
    """Guarda en WAV de 32 bits en coma flotante.

    Sin normalizar ni recortar: los stems conservan su nivel relativo y siguen
    sumando la mezcla, aunque alguno supere 0 dBFS.
    """
    ruta.parent.mkdir(parents=True, exist_ok=True)
    sf.write(ruta, onda.detach().cpu().numpy().T, FRECUENCIA, subtype="FLOAT")
