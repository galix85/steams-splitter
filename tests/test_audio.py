import numpy as np
import pytest
import soundfile as sf
import torch

from separador import audio


def _tono(sr, segundos=1.0, canales=2, amplitud=0.5):
    t = np.arange(int(sr * segundos)) / sr
    x = (amplitud * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    return np.stack([x] * canales, 1)


@pytest.mark.parametrize("ext", ["wav", "mp3", "flac", "WAV"])
def test_lee_los_tres_formatos(tmp_path, ext):
    ruta = tmp_path / f"a.{ext}"
    sf.write(ruta, _tono(44_100), 44_100, format=ext.upper())
    onda = audio.cargar(ruta)
    assert onda.dtype == torch.float32
    assert onda.shape[0] == 2
    assert abs(onda.shape[1] - 44_100) < 3000  # MP3 puede añadir relleno
    assert onda.abs().max() == pytest.approx(0.5, abs=0.05)


@pytest.mark.parametrize("canales", [1, 2, 6])
def test_siempre_estereo(tmp_path, canales):
    sf.write(tmp_path / "a.wav", _tono(44_100, canales=canales), 44_100)
    assert audio.cargar(tmp_path / "a.wav").shape == (2, 44_100)


def test_remuestrea_a_44100(tmp_path):
    sf.write(tmp_path / "a.wav", _tono(48_000), 48_000)
    assert audio.cargar(tmp_path / "a.wav").shape == (2, 44_100)


@pytest.mark.parametrize("nombre,contenido", [
    ("no_existe.wav", None),
    ("a.ogg", b"x"),
    ("roto.wav", b"esto no es audio"),
])
def test_entradas_no_validas(tmp_path, nombre, contenido):
    if contenido is not None:
        (tmp_path / nombre).write_bytes(contenido)
    with pytest.raises(audio.ErrorDeAudio):
        audio.cargar(tmp_path / nombre)


def test_fichero_vacio(tmp_path):
    sf.write(tmp_path / "a.wav", np.zeros((0, 2), np.float32), 44_100)
    with pytest.raises(audio.ErrorDeAudio):
        audio.cargar(tmp_path / "a.wav")


def test_guardar_no_normaliza_ni_recorta(tmp_path):
    onda = torch.full((2, 100), 1.5)
    audio.guardar(onda, tmp_path / "sub" / "a.wav")
    leido, sr = sf.read(tmp_path / "sub" / "a.wav", dtype="float32")
    assert sr == 44_100
    assert np.allclose(leido, 1.5)
