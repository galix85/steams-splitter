"""Command line: `separate song.wav -o output/`."""

import argparse
import os
import sys
import time
from pathlib import Path

# Must be set before importing torch
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from . import __version__, audio, demix, device, drums, drums_dsp, progress, weights  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="separate", description="Split songs (WAV, MP3, FLAC or M4A) into their parts."
    )
    parser.add_argument("songs", nargs="+", type=Path, help="input files")
    parser.add_argument("-o", "--output", type=Path, default=Path("output"),
                        help="output folder (default: output/)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--model", choices=demix.MODELS, default=demix.DEFAULT_MODEL,
                       help="best: RoFormer models, 6 stems (default). htdemucs_6s: 6 stems, "
                            "much faster. htdemucs_ft: 4 stems")
    group.add_argument("--compare", action="store_true",
                       help="run every model, each in its own subfolder")
    parser.add_argument("--drums", action="store_true",
                        help="also split the drums into kick, snare, toms, hi-hat and cymbals")
    parser.add_argument("--drum-method", choices=(*drums.METHODS, "dsp"), default="htroformer",
                        help="htroformer: best AI model (default). drumsep: AI model that "
                             "tells ride from crash. dsp: no AI or weights. dsp implies --drums")
    parser.add_argument("--device", choices=device.OPTIONS, default="auto")
    parser.add_argument("--shifts", type=int, default=1, choices=range(0, 11), metavar="N",
                        help="Demucs shifted passes: more is slightly better and slower. "
                             "Ignored by best")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def _process(song, target, model_name, model, drum_separator, chosen_device, args) -> None:
    wave = audio.load(song)
    progress.start(wave.shape[1] / audio.SAMPLE_RATE, model_name, drum_separator is not None)
    start = time.perf_counter()
    stems = demix.separate(model, wave, chosen_device, args.shifts)
    for name, stem in stems.items():
        audio.save(stem, target / f"{name}.wav")
    seconds = wave.shape[1] / audio.SAMPLE_RATE
    print(f"  {target}: {seconds:.1f} s of audio in {time.perf_counter() - start:.1f} s "
          f"({chosen_device})")

    if drum_separator is None:
        return
    start = time.perf_counter()
    folder = target / ("drums_dsp" if args.drum_method == "dsp" else "drums")
    for name, piece in drum_separator(stems["drums"]).items():
        audio.save(piece, folder / f"{name}.wav")
    print(f"  {folder}: drums separated in {time.perf_counter() - start:.1f} s")


def _drum_separator(args, chosen_device):
    """Return the function that splits the drums, or None if not requested."""
    if args.drum_method == "dsp":
        return drums_dsp.separate
    if not args.drums:
        return None
    engine = drums.load_model(args.drum_method, chosen_device)
    return lambda wave: drums.separate(engine, wave)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    names = [s.stem for s in args.songs]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        print(f"Error: several inputs share an output folder: {', '.join(repeated)}",
              file=sys.stderr)
        return 2

    try:
        chosen_device = device.choose(args.device)
    except RuntimeError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2

    selected = demix.MODELS if args.compare else (args.model,)
    failures = 0
    try:
        drum_separator = _drum_separator(args, chosen_device)
        for model_name in selected:
            model = demix.load_model(model_name, chosen_device)
            for song in args.songs:
                target = args.output / song.stem
                if args.compare:
                    target = target / model_name
                try:
                    _process(song, target, model_name, model, drum_separator, chosen_device, args)
                except audio.AudioError as error:
                    print(f"Error: {error}", file=sys.stderr)
                    failures += 1
    except (OSError, weights.IntegrityError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
