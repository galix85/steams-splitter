"""One log file per run, in logs/. It stays on this computer; nothing is sent anywhere."""

import contextlib
import os
import platform
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch

from . import __version__


def new_path() -> Path:
    """A new file name, unless the program that started this run already chose one."""
    if chosen := os.environ.get("SEPARATOR_LOG"):
        return Path(chosen)
    folder = Path(os.environ.get("SEPARATOR_LOGS", "logs"))
    return folder / f"{datetime.now():%Y-%m-%d_%H-%M-%S-%f}.log"


def write(path: Path, text: str) -> None:
    # logs get shared to report problems: leave the user name out of the paths
    text = text.replace(str(Path.home()), "~")
    with contextlib.suppress(OSError):  # a log must never break a separation
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as file:
            file.write(f"{datetime.now():%H:%M:%S} {text}\n")


class _Copy:
    """A terminal stream that also writes each finished line to the log."""

    def __init__(self, stream, path: Path):
        self.stream, self.path, self.line = stream, path, ""

    def write(self, text: str) -> int:
        written = self.stream.write(text)
        *lines, self.line = (self.line + text).split("\n")
        for line in lines:
            line = line.split("\r")[-1]  # a progress bar: only how it ended
            if line and not line.startswith("@"):  # "@": progress for the web page
                write(self.path, line)
        return written

    def __getattr__(self, name):
        return getattr(self.stream, name)


def _system(device: str) -> str:
    card = f" ({torch.cuda.get_device_name()})" if device == "cuda" else ""
    return (f"separator {__version__} | {platform.system()} {platform.release()} "
            f"{platform.machine()} | Python {platform.python_version()} | "
            f"torch {torch.__version__} | device: {device}{card}")


@contextlib.contextmanager
def record(path: Path, device: str, options: str):
    """Keep everything the run prints, how long it took and how it failed."""
    write(path, _system(device))
    write(path, options)
    start = time.perf_counter()
    out, err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _Copy(out, path), _Copy(err, path)
    try:
        yield
    except BaseException:
        write(path, f"result: FAILED\n{traceback.format_exc().rstrip()}")
        raise
    finally:
        sys.stdout, sys.stderr = out, err
        write(path, f"run ended after {time.perf_counter() - start:.1f} s")
