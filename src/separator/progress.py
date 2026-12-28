"""Progress lines for the web interface, printed only if SEPARATOR_PROGRESS is set.

Work is counted in the seconds it takes on an Apple M1. Each model reports after every
chunk it processes, so the interface can also tell how fast this computer is.
"""

import contextlib
import math
import os

# seconds of work per second of audio, measured on an Apple M1
RATES = {
    "bs-roformer": 1.45,
    "vocals": 1.27,
    "guitar": 0.44,
    "drums": 0.8,
    "htdemucs_6s": 0.15,
    "htdemucs_ft": 0.6,
}
RATES["best"] = RATES["bs-roformer"] + RATES["vocals"] + RATES["guitar"]

_done = 0.0


def emit(kind: str, *values) -> None:
    if os.environ.get("SEPARATOR_PROGRESS"):
        print(f"@{kind}", *values, flush=True)


def start(seconds: float, model: str, drums: bool) -> None:
    """Announce the work for one song of `seconds` of audio."""
    global _done
    _done = 0.0
    rate = RATES[model] + (RATES["drums"] if drums else 0)
    emit("total", round(rate * seconds, 2), round(seconds, 2))


def chunks(length: int, chunk_size: int, overlaps: int) -> int:
    """How many chunks the RoFormer overlap-add loop runs for `length` samples."""
    step = chunk_size // overlaps
    border = chunk_size - step
    if length > 2 * border and border > 0:
        length += 2 * border
    return math.ceil(length / step)


@contextlib.contextmanager
def track(model, calls: int, work: float):
    """Report `work` as done, in `calls` equal parts, while `model` runs."""
    count = 0

    def after_forward(*_):
        global _done
        nonlocal count
        count += 1
        if count <= calls:
            _done += work / calls
            emit("done", round(_done, 2))

    handle = model.register_forward_hook(after_forward)
    try:
        yield
    finally:
        handle.remove()
