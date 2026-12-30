"""Device selection: CUDA, Apple Silicon (MPS) or CPU."""

import platform
import re

import torch

OPTIONS = ("auto", "cuda", "mps", "cpu")


def cuda_supported() -> bool:
    """A CUDA card that this PyTorch build has code for."""
    if not torch.cuda.is_available():
        return False
    # an old card is reported as available and then fails halfway through a song
    built = [int(m[1]) for a in torch.cuda.get_arch_list() if (m := re.match(r"sm_(\d+)", a))]
    major, minor = torch.cuda.get_device_capability()
    return not built or major * 10 + minor >= min(built)


def available(name: str) -> bool:
    if name == "cuda":
        return cuda_supported()
    if name == "mps":
        # Intel Macs stop at PyTorch 2.2, whose MPS cannot run these models
        return platform.machine() == "arm64" and torch.backends.mps.is_available()
    return name == "cpu"


def choose(preferred: str = "auto") -> str:
    if preferred == "auto":
        chosen = next(d for d in ("cuda", "mps", "cpu") if available(d))
        if chosen == "cpu" and torch.cuda.is_available():
            print("This graphics card is too old for this PyTorch build: using the processor.")
        return chosen
    if not available(preferred):
        raise RuntimeError(f"device '{preferred}' is not available on this machine")
    return preferred
