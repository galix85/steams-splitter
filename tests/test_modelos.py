"""Pruebas con los modelos reales: `uv run pytest -m modelos`."""

import numpy as np
import pytest
import soundfile as sf

from audio_sintetico import escribir, pistas
from separador import cli

pytestmark = pytest.mark.modelos


def _leer(ruta):
    return sf.read(ruta, dtype="float32")[0].T


def _correlacion(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


@pytest.fixture(scope="module")
def datos(tmp_path_factory):
    carpeta = tmp_path_factory.mktemp("datos")
    escribir(carpeta, duracion=30.0)
    return carpeta


@pytest.mark.parametrize("modelo,esperados", [
    ("htdemucs_6s", {"voz", "bateria", "bajo", "guitarra", "piano", "otros"}),
    ("htdemucs_ft", {"voz", "bateria", "bajo", "otros"}),
])
def test_fase1_con_30_segundos(datos, tmp_path, modelo, esperados):
    assert cli.main([str(datos / "mezcla.wav"), "-o", str(tmp_path), "--modelo", modelo]) == 0
    salida = tmp_path / "mezcla"
    stems = {p.stem: _leer(p) for p in salida.glob("*.wav")}
    assert set(stems) == esperados

    mezcla = _leer(datos / "mezcla.wav")
    assert all(s.shape == mezcla.shape for s in stems.values())
    # sin normalizar por separado, los stems suman aproximadamente la mezcla
    assert _correlacion(sum(stems.values()), mezcla) > 0.95
    bateria = pistas(30.0)["bateria"]
    assert _correlacion(stems["bateria"], np.stack([bateria, bateria])) > 0.8


def test_fase2_bombo_y_caja(datos, tmp_path):
    assert cli.main([str(datos / "stems" / "bateria.wav"), "-o", str(tmp_path), "--bateria"]) == 0
    salida = tmp_path / "bateria" / "bateria"
    piezas = {p.stem: _leer(p) for p in salida.glob("*.wav")}
    assert set(piezas) == {"bombo", "caja", "toms", "hihat", "ride", "crash"}
    bombo = _leer(datos / "piezas" / "bombo.wav")
    assert _correlacion(piezas["bombo"], bombo) > 0.8
