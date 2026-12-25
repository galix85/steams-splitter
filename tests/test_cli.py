import pytest
import torch

from separador import cli, demezcla, dispositivo


def test_nombres_repetidos(capsys):
    assert cli.main(["a/x.wav", "b/x.mp3"]) == 2
    assert "carpeta de salida" in capsys.readouterr().err


def test_dispositivo_no_disponible(capsys):
    if torch.cuda.is_available():
        pytest.skip("hay CUDA")
    assert cli.main(["x.wav", "--dispositivo", "cuda"]) == 2


def test_dispositivo_auto_elige_uno_disponible():
    assert dispositivo.disponible(dispositivo.elegir("auto"))


def test_modelo_y_comparar_son_excluyentes():
    with pytest.raises(SystemExit):
        cli.crear_parser().parse_args(["x.wav", "--comparar", "--modelo", "htdemucs_ft"])


def test_salida_una_carpeta_por_cancion(tmp_path, monkeypatch):
    """La cadena completa de la CLI, con un modelo falso."""
    import numpy as np
    import soundfile as sf

    sf.write(tmp_path / "tema.flac", np.zeros((4410, 2)), 44_100)
    monkeypatch.setattr(demezcla, "cargar_modelo", lambda nombre: nombre)
    monkeypatch.setattr(demezcla, "separar", lambda m, onda, d, p: {"voz": onda, "otros": onda})
    assert cli.main([str(tmp_path / "tema.flac"), "-o", str(tmp_path / "s"), "--comparar"]) == 0
    for modelo in demezcla.MODELOS:
        assert sorted(p.name for p in (tmp_path / "s" / "tema" / modelo).iterdir()) == [
            "otros.wav", "voz.wav"]


def test_una_entrada_mala_no_detiene_las_demas(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf

    sf.write(tmp_path / "bien.wav", np.zeros((4410, 2)), 44_100)
    monkeypatch.setattr(demezcla, "cargar_modelo", lambda nombre: nombre)
    monkeypatch.setattr(demezcla, "separar", lambda m, onda, d, p: {"voz": onda})
    assert cli.main([str(tmp_path / "mal.wav"), str(tmp_path / "bien.wav"),
                     "-o", str(tmp_path / "s")]) == 1
    assert (tmp_path / "s" / "bien" / "voz.wav").exists()
