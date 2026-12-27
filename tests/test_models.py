"""Tests with the real models: `uv run pytest -m models`."""

import numpy as np
import pytest
import soundfile as sf

from separator import cli
from synthetic_audio import tracks, write

pytestmark = pytest.mark.models


def _read(path):
    return sf.read(path, dtype="float32")[0].T


def _correlation(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    folder = tmp_path_factory.mktemp("data")
    write(folder, duration=30.0)
    return folder


@pytest.mark.parametrize("model,expected", [
    ("best", {"vocals", "drums", "bass", "guitar", "piano", "other"}),
    ("htdemucs_6s", {"vocals", "drums", "bass", "guitar", "piano", "other"}),
    ("htdemucs_ft", {"vocals", "drums", "bass", "other"}),
])
def test_stage1_with_30_seconds(data, tmp_path, model, expected):
    assert cli.main([str(data / "mix.wav"), "-o", str(tmp_path), "--model", model]) == 0
    output = tmp_path / "mix"
    stems = {p.stem: _read(p) for p in output.glob("*.wav")}
    assert set(stems) == expected

    mix = _read(data / "mix.wav")
    assert all(s.shape == mix.shape for s in stems.values())
    # without per-stem normalization, the stems roughly add up to the mix
    assert _correlation(sum(stems.values()), mix) > 0.95
    drums = tracks(30.0)["drums"]
    assert _correlation(stems["drums"], np.stack([drums, drums])) > 0.8


def test_stage2_kick_and_snare(data, tmp_path):
    assert cli.main([str(data / "stems" / "drums.wav"), "-o", str(tmp_path), "--drums"]) == 0
    output = tmp_path / "drums" / "drums"
    pieces = {p.stem: _read(p) for p in output.glob("*.wav")}
    assert set(pieces) == {"kick", "snare", "toms", "hihat", "cymbals", "other"}
    kick = _read(data / "pieces" / "kick.wav")
    assert _correlation(pieces["kick"], kick) > 0.8
