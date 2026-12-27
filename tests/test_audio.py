import av
import numpy as np
import pytest
import soundfile as sf
import torch

from separator import audio


def _tone(sr, seconds=1.0, channels=2, amplitude=0.5):
    t = np.arange(int(sr * seconds)) / sr
    x = (amplitude * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    return np.stack([x] * channels, 1)


@pytest.mark.parametrize("ext", ["wav", "mp3", "flac", "WAV"])
def test_reads_libsndfile_formats(tmp_path, ext):
    path = tmp_path / f"a.{ext}"
    sf.write(path, _tone(44_100), 44_100, format=ext.upper())
    wave = audio.load(path)
    assert wave.dtype == torch.float32
    assert wave.shape[0] == 2
    assert abs(wave.shape[1] - 44_100) < 3000  # MP3 may add padding
    assert wave.abs().max() == pytest.approx(0.5, abs=0.05)


def _write_m4a(path, data, sr, codec):
    with av.open(str(path), "w") as container:
        stream = container.add_stream(codec, rate=sr, layout="stereo")
        integers = (data.T * 32767).astype(np.int16)
        frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(integers), "s16p", "stereo")
        frame.sample_rate = sr
        converter = av.AudioResampler(format=stream.format, layout="stereo", rate=sr)
        for converted in converter.resample(frame) + converter.resample(None):
            container.mux(stream.encode(converted))
        container.mux(stream.encode(None))


@pytest.mark.parametrize("codec", ["aac", "alac"])
def test_reads_m4a(tmp_path, codec):
    _write_m4a(tmp_path / "a.m4a", _tone(44_100), 44_100, codec)
    wave = audio.load(tmp_path / "a.m4a")
    assert wave.dtype == torch.float32
    assert wave.shape[0] == 2
    assert abs(wave.shape[1] - 44_100) < 3000  # AAC may add padding
    assert wave.abs().max() == pytest.approx(0.5, abs=0.05)


@pytest.mark.parametrize("channels", [1, 2, 6])
def test_always_stereo(tmp_path, channels):
    sf.write(tmp_path / "a.wav", _tone(44_100, channels=channels), 44_100)
    assert audio.load(tmp_path / "a.wav").shape == (2, 44_100)


def test_resamples_to_44100(tmp_path):
    sf.write(tmp_path / "a.wav", _tone(48_000), 48_000)
    assert audio.load(tmp_path / "a.wav").shape == (2, 44_100)


@pytest.mark.parametrize("name,content", [
    ("missing.wav", None),
    ("a.ogg", b"x"),
    ("broken.wav", b"this is not audio"),
    ("broken.m4a", b"this is not audio"),
])
def test_invalid_inputs(tmp_path, name, content):
    if content is not None:
        (tmp_path / name).write_bytes(content)
    with pytest.raises(audio.AudioError):
        audio.load(tmp_path / name)


def test_empty_file(tmp_path):
    sf.write(tmp_path / "a.wav", np.zeros((0, 2), np.float32), 44_100)
    with pytest.raises(audio.AudioError):
        audio.load(tmp_path / "a.wav")


def test_save_neither_normalizes_nor_clips(tmp_path):
    wave = torch.full((2, 100), 1.5)
    audio.save(wave, tmp_path / "sub" / "a.wav")
    read, sr = sf.read(tmp_path / "sub" / "a.wav", dtype="float32")
    assert sr == 44_100
    assert np.allclose(read, 1.5)
