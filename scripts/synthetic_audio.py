"""Generate synthetic audio with known tracks, for testing and measuring.

It does not sound like a real recording: it is meant to check that the pipeline
works and to compare runs, not to judge the musical quality of a model.

    python scripts/synthetic_audio.py output_dir
"""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44_100


def _hits(duration, instants, sound):
    track = np.zeros(int(duration * SR), dtype=np.float32)
    for t in instants:
        i = int(t * SR)
        n = min(len(sound), len(track) - i)
        if n > 0:
            track[i : i + n] += sound[:n]
    return track


def _t(seconds):
    return np.arange(int(seconds * SR)) / SR


def _bandpass(x, low, high):
    spectrum = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    spectrum[(f < low) | (f > high)] = 0
    return np.fft.irfft(spectrum, len(x))


def drum_pieces(duration=30.0, beat=0.5):
    """{piece: mono track}. Each piece plays alone in its track."""
    rng = np.random.default_rng(0)

    def noise(sec, low, high, decay):
        t = _t(sec)
        r = _bandpass(rng.standard_normal(len(t)), low, high)
        return (r / np.abs(r).max() * np.exp(-t / decay)).astype(np.float32)

    def tone(sec, f0, f1, decay):
        t = _t(sec)
        f = f1 + (f0 - f1) * np.exp(-t / 0.04)
        return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / decay)).astype(np.float32)

    n = int(duration / beat)
    at = lambda count, first, every: [(first + k * every) * beat for k in range(count)]
    return {
        "kick": 0.6 * _hits(duration, at(n // 2, 0, 2), tone(0.4, 140, 48, 0.12)),
        "snare": 0.35 * _hits(duration, at(n // 2, 1, 2),
                              noise(0.3, 900, 9000, 0.07) + tone(0.3, 260, 190, 0.08)),
        "toms": 0.35 * _hits(duration, at(n // 8, 7.5, 8), tone(0.5, 180, 105, 0.15)),
        "hihat": 0.15 * _hits(duration, at(n * 2, 0, 0.5), noise(0.1, 7000, 16000, 0.02)),
        "ride": 0.12 * _hits(duration, at(n // 4, 2.5, 4),
                             noise(1.0, 3000, 6000, 0.35) + 0.3 * tone(1.0, 3100, 3100, 0.4)),
        "crash": 0.2 * _hits(duration, at(n // 16, 0, 16), noise(2.0, 3500, 14000, 0.6)),
    }


def tracks(duration=30.0):
    """{stem: mono track}: drums, bass and chords."""
    t = _t(duration)
    drums = sum(drum_pieces(duration).values())

    def sequence(notes, per_note, harmonics, decay):
        output = np.zeros_like(t, dtype=np.float32)
        length = int(per_note * SR)
        u = _t(per_note)
        for k in range(int(duration / per_note)):
            chord = notes[k % len(notes)]
            voice = sum(a * np.sin(2 * np.pi * f * (h + 1) * u)
                        for f in chord for h, a in enumerate(harmonics))
            envelope = np.minimum(1, u / 0.01) * np.exp(-u / decay)
            output[k * length : (k + 1) * length] = voice * envelope / len(chord)
        return output

    bass = 0.3 * sequence([[55.0], [43.65], [65.41], [49.0]], 1.0, [1, 0.5, 0.25], 0.8)
    chords = 0.2 * sequence(
        [[220.0, 261.63, 329.63], [174.61, 220.0, 261.63],
         [261.63, 329.63, 392.0], [196.0, 246.94, 293.66]],
        1.0, [1, 0.4, 0.2, 0.1], 0.6)
    return {"drums": drums.astype(np.float32), "bass": bass, "other": chords}


def write(folder: Path, duration=30.0):
    folder.mkdir(parents=True, exist_ok=True)
    for group, content in (("stems", tracks(duration)), ("pieces", drum_pieces(duration))):
        (folder / group).mkdir(exist_ok=True)
        for name, x in content.items():
            sf.write(folder / group / f"{name}.wav", np.stack([x, x], 1), SR, subtype="FLOAT")
    mix = sum(tracks(duration).values())
    sf.write(folder / "mix.wav", np.stack([mix, mix], 1), SR, subtype="FLOAT")


if __name__ == "__main__":
    write(Path(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic"))
