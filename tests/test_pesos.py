import hashlib

import pytest

from separador import pesos


@pytest.fixture
def origen(tmp_path, monkeypatch):
    monkeypatch.setenv("SEPARADOR_CACHE", str(tmp_path / "cache"))
    fuente = tmp_path / "modelo.bin"
    fuente.write_bytes(b"pesos" * 1000)
    return pesos.Fichero(fuente.as_uri(), hashlib.sha256(fuente.read_bytes()).hexdigest())


def test_descarga_y_verifica(origen):
    ruta = pesos.obtener(origen, "m")
    assert pesos.sha256_de(ruta) == origen.sha256


def test_sustituye_una_copia_local_corrupta(origen):
    ruta = pesos.obtener(origen, "m")
    ruta.write_bytes(b"manipulado")
    assert pesos.sha256_de(pesos.obtener(origen, "m")) == origen.sha256


def test_rechaza_un_sha256_distinto_y_no_deja_restos(origen):
    malo = pesos.Fichero(origen.url, "0" * 64)
    with pytest.raises(pesos.ErrorDeIntegridad):
        pesos.obtener(malo, "m")
    assert list((pesos.carpeta_cache() / "m").iterdir()) == []


def test_todos_los_pesos_llevan_sha256_completo():
    for ficheros in (*pesos.DEMUCS.values(), pesos.DRUMSEP):
        for f in ficheros:
            assert len(f.sha256) == 64 and int(f.sha256, 16) >= 0
            assert f.url.startswith("https://")
