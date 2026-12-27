"""Measure time, quality (SDR) and bleed (SIR) against known reference tracks.

    uv run --with imageio-ffmpeg python scripts/measure.py --musdb folder/with/stems.mp4
    uv run python scripts/measure.py

- SDR: how close the estimated stem is to the original (dB, higher is better).
- SIR: how much of its own signal there is versus other tracks' (dB, higher is less
  bleed). Computed by projecting each estimate onto the references with one gain per
  track: a simple approximation, not comparable with museval figures.

With --musdb the 7 s excerpts of MUSDB18 are used (only for local measurement; they
are not redistributed). Without it, the synthetic drums of synthetic_audio.py are
measured.
"""

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from synthetic_audio import write  # noqa: E402

from separator import audio, demix, device, drums, drums_dsp  # noqa: E402

SILENCE = 1e-6  # mean power: below -60 dBFS there is nothing to measure


def sdr(reference, estimate):
    return 10 * np.log10(np.sum(reference**2) / (np.sum((reference - estimate) ** 2) + 1e-12))


def sir(references, target, estimate):
    names = list(references)
    a = np.stack([references[n].ravel() for n in names], 1).astype(np.float64)
    gains = np.linalg.lstsq(a, estimate.ravel().astype(np.float64), rcond=None)[0]
    parts = a * gains
    i = names.index(target)
    own = np.sum(parts[:, i] ** 2)
    others = np.sum((parts.sum(1) - parts[:, i]) ** 2)
    return 10 * np.log10((own + 1e-12) / (others + 1e-12))


def measure(references, estimates, results):
    for name, ref in references.items():
        if np.mean(ref**2) < SILENCE:
            continue
        results.setdefault(name, []).append(
            (sdr(ref, estimates[name]), sir(references, name, estimates[name])))


def table(title, rows_by_variant):
    print(f"\n### {title}\n")
    variants = list(rows_by_variant)
    print("| Track | " + " | ".join(f"SDR {v} | SIR {v}" for v in variants) + " |")
    print("|---" * (1 + 2 * len(variants)) + "|")
    for track in rows_by_variant[variants[0]]:
        cells = []
        for v in variants:
            d, i = np.median(np.array(rows_by_variant[v][track]), axis=0)
            cells += [f"{d:.1f}", f"{i:.1f}"]
        print(f"| {track} | " + " | ".join(cells) + " |")


def read_stems(path, ffmpeg, temp):
    """MUSDB: tracks 1-4 of the mp4 = drums, bass, other, vocals."""
    output = {}
    for index, name in enumerate(("drums", "bass", "other", "vocals"), start=1):
        wav = temp / f"{name}.wav"
        subprocess.run([ffmpeg, "-loglevel", "error", "-y", "-i", path, "-map", f"0:{index}",
                        "-c:a", "pcm_f32le", wav], check=True)
        output[name] = audio.load(wav).numpy()
    return output


def measure_musdb(folder, chosen_device):
    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    songs = sorted(Path(folder).glob("*.stem.mp4"))
    total = {}
    for model_name in demix.MODELS:
        model = demix.load_model(model_name, chosen_device)
        results, seconds, start = {}, 0.0, time.perf_counter()
        for song in songs:
            with tempfile.TemporaryDirectory() as t:
                refs = read_stems(song, ffmpeg, Path(t))
            mix = torch.from_numpy(sum(refs.values()))
            est = {k: v.numpy() for k, v in
                   demix.separate(model, mix, chosen_device).items()}
            # MUSDB has no guitar or piano tracks: in its references they are in "other"
            for extra in ("guitar", "piano"):
                if extra in est:
                    est["other"] = est["other"] + est.pop(extra)
            measure(refs, est, results)
            seconds += mix.shape[1] / audio.SAMPLE_RATE
        print(f"\n{model_name}: {len(songs)} excerpts, {seconds:.0f} s of audio in "
              f"{time.perf_counter() - start:.0f} s ({chosen_device})")
        total[model_name] = results
    table("MUSDB18, 7 s per song (median, dB)", total)


def measure_drums(chosen_device):
    with tempfile.TemporaryDirectory() as t:
        folder = Path(t)
        write(folder)
        refs = {p.stem: audio.load(p).numpy() for p in sorted((folder / "pieces").iterdir())}
        alone = audio.load(folder / "stems" / "drums.wav")
        mix = audio.load(folder / "mix.wav")

    engines = {name: drums.load_model(name, chosen_device) for name in drums.METHODS}
    stem = demix.separate(demix.load_model(demix.DEFAULT_MODEL, chosen_device), mix, chosen_device)["drums"]

    # option B does not tell ride from crash: both methods are compared on "cymbals"
    def merge_cymbals(pieces):
        if "ride" in pieces:
            pieces["cymbals"] = pieces.pop("ride") + pieces.pop("crash")
        return pieces

    refs = merge_cymbals(refs)
    methods = {name: engine.separate for name, engine in engines.items()}
    methods["dsp"] = drums_dsp.separate
    for variant, source in (("stage 2 alone", alone), ("stages 1+2", stem)):
        total = {}
        for method, separate in methods.items():
            start = time.perf_counter()
            est = merge_cymbals({k: v.numpy() for k, v in separate(source).items()})
            print(f"{method}, {variant}: {time.perf_counter() - start:.1f} s")
            total[method] = {}
            measure(refs, est, total[method])
        table(f"Synthetic drums, 30 s, {variant} (dB)", total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--musdb", type=Path)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    chosen_device = device.choose(args.device)
    if args.musdb:
        measure_musdb(args.musdb, chosen_device)
    else:
        measure_drums(chosen_device)
