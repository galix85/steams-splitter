"""Audio reading and writing. The whole pipeline works in stereo at 44.1 kHz."""

from pathlib import Path

import av
import julius
import numpy as np
import soundfile as sf
import torch

SAMPLE_RATE = 44_100
EXTENSIONS = (".wav", ".mp3", ".flac", ".m4a")


class AudioError(ValueError):
    """The input cannot be used."""


def _read_m4a(path: Path) -> tuple[np.ndarray, int]:
    """Read an M4A (AAC or ALAC), which libsndfile does not support, using PyAV.

    Returns the same as `sf.read`: (samples, channels) and the sample rate.
    """
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise AudioError(f"{path.name} contains no audio")
        stream = container.streams.audio[0]
        # Only changes the sample type: keeps channels and sample rate
        converter = av.AudioResampler(format="fltp")
        chunks = [
            converted.to_ndarray()
            for frame in container.decode(stream)
            for converted in converter.resample(frame)
        ]
        sample_rate = stream.rate
    if not chunks:
        raise AudioError(f"{path.name} contains no audio")
    return np.concatenate(chunks, axis=1).T, sample_rate


def load(path: Path) -> torch.Tensor:
    """Read a WAV, MP3, FLAC or M4A and return a (2, samples) tensor at 44.1 kHz."""
    path = Path(path)
    if not path.is_file():
        raise AudioError(f"file not found: {path}")
    if path.suffix.lower() not in EXTENSIONS:
        raise AudioError(f"unsupported format: {path.name} (WAV, MP3, FLAC and M4A are supported)")
    try:
        if path.suffix.lower() == ".m4a":
            data, sample_rate = _read_m4a(path)
        else:
            data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    except (sf.LibsndfileError, av.FFmpegError) as error:
        raise AudioError(f"cannot read {path.name}: {error}") from error
    if not len(data):
        raise AudioError(f"{path.name} contains no audio")
    if not np.isfinite(data).all():
        raise AudioError(f"{path.name} contains invalid values")

    wave = torch.from_numpy(data.T.copy())
    if wave.shape[0] == 1:
        wave = wave.repeat(2, 1)
    elif wave.shape[0] > 2:
        print(f"Warning: {path.name} has {wave.shape[0]} channels; using the first two")
        wave = wave[:2]
    if sample_rate != SAMPLE_RATE:
        wave = julius.resample_frac(wave, sample_rate, SAMPLE_RATE)
    return wave


def save(wave: torch.Tensor, path: Path) -> None:
    """Save as 32-bit floating point WAV.

    No normalization or clipping: stems keep their relative level and still add
    up to the mix, even if one goes above 0 dBFS.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wave.detach().cpu().numpy().T, SAMPLE_RATE, subtype="FLOAT")
