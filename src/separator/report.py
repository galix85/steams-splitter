"""report.txt: a readable summary of how a song was separated, next to its tracks."""

import contextlib
from datetime import datetime
from pathlib import Path

NAME = "report.txt"
MODES = {"best": "Best quality", "htdemucs_6s": "Fast", "htdemucs_ft": "Demucs, 4 stems"}
ALGORITHMS = {
    "best": ("BS-RoFormer SW (drums, bass, piano)",
             "Mel-Band RoFormer (vocals: Kimberley Jensen, guitar: becruily)"),
    "htdemucs_6s": ("Demucs htdemucs_6s",),
    "htdemucs_ft": ("Demucs htdemucs_ft",),
    "htroformer": ("HT-RoFormer (drum pieces)",),
    "drumsep": ("DrumSep, MDX23C (drum pieces)",),
    "dsp": ("NMF without AI (drum pieces)",),
}


# the order of the page
ORDER = ("vocals", "drums", "bass", "guitar", "piano", "kick", "snare", "toms", "hihat",
         "cymbals", "other")


def duration(seconds: float) -> str:
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest:02d} s" if minutes else f"{rest} s"


def write(folder: Path, song: str, result: str, model: str, drums: str | None, log: Path,
          **facts) -> None:
    """facts, when known: length, device, stems_seconds, drums_seconds, tracks, pieces, reason."""
    length = facts.get("length")
    if length:
        song += f" ({int(length // 60)}:{int(length % 60):02d})"
    algorithms = [*ALGORITHMS[model], *(ALGORITHMS[drums] if drums else ())]
    rows = [("Song", [song]), ("Result", [result])]
    if reason := facts.get("reason"):
        rows.append(("Reason", [reason]))
    rows += [("Date", [f"{datetime.now():%Y-%m-%d %H:%M}"]),
             ("Mode", [MODES[model] + (", drums split" if drums else "")]),
             ("Algorithms", algorithms)]
    if device := facts.get("device"):
        names = {"mps": "Apple GPU (mps)", "cuda": "NVIDIA GPU (cuda)", "cpu": "Processor (cpu)"}
        rows.append(("Ran on", [names[device]]))
    if (stems := facts.get("stems_seconds")) is not None:
        pieces = facts.get("drums_seconds")
        time = duration(stems + (pieces or 0))
        if pieces is not None:
            time += f" (stems {duration(stems)}, drums {duration(pieces)})"
        rows.append(("Time", [time]))
    if tracks := facts.get("tracks"):
        groups = [tracks, facts.get("pieces")]
        rows.append(("Tracks", [", ".join(sorted(g, key=ORDER.index)) for g in groups if g]))
    rows.append(("Log", [str(log)]))
    text = "".join(f"{label + ':' if i == 0 else '':13}{value}\n"
                   for label, values in rows for i, value in enumerate(values))
    with contextlib.suppress(OSError):  # a report must never break a separation
        folder.mkdir(parents=True, exist_ok=True)
        (folder / NAME).write_text(text.replace(str(Path.home()), "~"), encoding="utf-8")
