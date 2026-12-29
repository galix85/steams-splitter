import numpy as np
import pytest
import soundfile as sf
import torch

from separator import cli, demix, device, drums


def test_repeated_names(capsys):
    assert cli.main(["a/x.wav", "b/x.mp3"]) == 2
    assert "output folder" in capsys.readouterr().err


def test_unavailable_device(capsys):
    if torch.cuda.is_available():
        pytest.skip("CUDA is present")
    assert cli.main(["x.wav", "--device", "cuda"]) == 2


def test_auto_device_picks_an_available_one():
    assert device.available(device.choose("auto"))


def test_model_and_compare_are_exclusive():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["x.wav", "--compare", "--model", "htdemucs_ft"])


def test_output_one_folder_per_song(tmp_path, monkeypatch):
    """The whole CLI pipeline, with a fake model."""
    sf.write(tmp_path / "track.flac", np.zeros((4410, 2)), 44_100)
    monkeypatch.setattr(demix, "load_model", lambda name, chosen: name)
    monkeypatch.setattr(demix, "separate", lambda m, wave, d, s: {"vocals": wave, "other": wave})
    assert cli.main([str(tmp_path / "track.flac"), "-o", str(tmp_path / "s"), "--compare"]) == 0
    for model in demix.MODELS:
        assert sorted(p.name for p in (tmp_path / "s" / "track" / model).iterdir()) == [
            "other.wav", "report.txt", "vocals.wav"]


def test_a_bad_input_does_not_stop_the_others(tmp_path, monkeypatch):
    sf.write(tmp_path / "good.wav", np.zeros((4410, 2)), 44_100)
    monkeypatch.setattr(demix, "load_model", lambda name, chosen: name)
    monkeypatch.setattr(demix, "separate", lambda m, wave, d, s: {"vocals": wave})
    assert cli.main([str(tmp_path / "bad.wav"), str(tmp_path / "good.wav"),
                     "-o", str(tmp_path / "s")]) == 1
    assert (tmp_path / "s" / "good" / "vocals.wav").exists()


def test_drums_receive_the_stage_1_stem(tmp_path, monkeypatch):
    sf.write(tmp_path / "a.mp3", np.zeros((4410, 2)), 44_100)
    stem = torch.full((2, 10), 0.25)
    monkeypatch.setattr(demix, "load_model", lambda name, chosen: name)
    monkeypatch.setattr(demix, "separate", lambda *a: {"drums": stem, "vocals": stem * 0})
    monkeypatch.setattr(drums, "load_model", lambda method, chosen: "engine")
    received = []
    monkeypatch.setattr(drums, "separate",
                        lambda engine, wave: received.append(wave) or {"kick": wave})
    assert cli.main([str(tmp_path / "a.mp3"), "-o", str(tmp_path / "s"), "--drums"]) == 0
    assert torch.equal(received[0], stem)
    assert (tmp_path / "s" / "a" / "drums" / "kick.wav").exists()


def test_option_b_does_not_load_drumsep(tmp_path, monkeypatch):
    sf.write(tmp_path / "a.wav", np.zeros((4410, 2)), 44_100)
    monkeypatch.setattr(demix, "load_model", lambda name, chosen: name)
    monkeypatch.setattr(demix, "separate", lambda m, wave, d, s: {"drums": wave})
    monkeypatch.setattr(drums, "load_model", lambda method, chosen: pytest.fail("must not be loaded"))
    assert cli.main([str(tmp_path / "a.wav"), "-o", str(tmp_path / "s"),
                     "--drum-method", "dsp"]) == 0
    names = sorted(p.stem for p in (tmp_path / "s" / "a" / "drums_dsp").iterdir())
    assert names == ["cymbals", "hihat", "kick", "snare", "toms"]
