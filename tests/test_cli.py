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


def test_bateria_recibe_el_stem_de_la_fase_1(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf

    from separador import bateria

    sf.write(tmp_path / "a.mp3", np.zeros((4410, 2)), 44_100)
    stem = torch.full((2, 10), 0.25)
    monkeypatch.setattr(demezcla, "cargar_modelo", lambda nombre: nombre)
    monkeypatch.setattr(demezcla, "separar", lambda *a: {"bateria": stem, "voz": stem * 0})
    monkeypatch.setattr(bateria, "cargar_modelo", lambda equipo: "motor")
    recibido = []
    monkeypatch.setattr(bateria, "separar",
                        lambda motor, onda: recibido.append(onda) or {"bombo": onda})
    assert cli.main([str(tmp_path / "a.mp3"), "-o", str(tmp_path / "s"), "--bateria"]) == 0
    assert torch.equal(recibido[0], stem)
    assert (tmp_path / "s" / "a" / "bateria" / "bombo.wav").exists()


def test_opcion_b_no_carga_drumsep(tmp_path, monkeypatch):
    import numpy as np
    import soundfile as sf

    from separador import bateria

    sf.write(tmp_path / "a.wav", np.zeros((4410, 2)), 44_100)
    monkeypatch.setattr(demezcla, "cargar_modelo", lambda nombre: nombre)
    monkeypatch.setattr(demezcla, "separar", lambda m, onda, d, p: {"bateria": onda})
    monkeypatch.setattr(bateria, "cargar_modelo", lambda equipo: pytest.fail("no debe cargarse"))
    assert cli.main([str(tmp_path / "a.wav"), "-o", str(tmp_path / "s"),
                     "--metodo-bateria", "dsp"]) == 0
    nombres = sorted(p.stem for p in (tmp_path / "s" / "a" / "bateria_dsp").iterdir())
    assert nombres == ["bombo", "caja", "hihat", "platos", "toms"]
