"""Device selection: CUDA, Apple Silicon (MPS) or CPU."""

import platform

import torch

OPTIONS = ("auto", "cuda", "mps", "cpu")


def available(name: str) -> bool:
    if name == "cuda":
        return torch.cuda.is_available()
    if name == "mps":
        # Intel Macs stop at PyTorch 2.2, whose MPS cannot run these models
        return platform.machine() == "arm64" and torch.backends.mps.is_available()
    return name == "cpu"


def choose(preferred: str = "auto") -> str:
    if preferred == "auto":
        return next(d for d in ("cuda", "mps", "cpu") if available(d))
    if not available(preferred):
        raise RuntimeError(f"device '{preferred}' is not available on this machine")
    return preferred
