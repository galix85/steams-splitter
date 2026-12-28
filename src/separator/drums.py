"""Stage 2: split the drums into pieces.

- htroformer (default): HT-RoFormer. kick, snare, toms, hi-hat, cymbals and other.
- drumsep: DrumSep (MDX23C). Worse in our measurements, but tells ride from crash.
"""

import math
import warnings
from pathlib import Path

import torch
from bs_roformer import demix_track, get_model_from_config
from bs_roformer.utils import chunk_geometry
from mdxnet_infer import MDX23CInference

from . import progress, roformer, weights
from .audio import SAMPLE_RATE

METHODS = ("htroformer", "drumsep")

# model name -> output name
NAMES = {
    "kick": "kick",
    "snare": "snare",
    "tom": "toms",
    "toms": "toms",
    "hihat": "hihat",
    "hh": "hihat",
    "cymbal": "cymbals",
    "ride": "ride",
    "crash": "crash",
    "other": "other",
}


class HTRoformerDrums:
    def __init__(self, device: str):
        self.device = device
        # copy of the config published next to the weights
        self.config = roformer._read_config(Path(__file__).with_name("htr_drumsep.yaml"))
        checkpoint = weights.fetch(weights.HTROFORMER_DRUMS, "drumsep-htroformer")
        model = get_model_from_config("ht_roformer", self.config)
        # weights_only so that the checkpoint cannot execute code
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state.get("state_dict", state))
        self.model = model.to(device).eval()

    def separate(self, wave: torch.Tensor) -> dict[str, torch.Tensor]:
        # chunks start every `step` samples, and the last one sits against the end
        chunk_size, overlaps = chunk_geometry(self.config)
        calls = math.ceil(max(wave.shape[1] - chunk_size, 0) / (chunk_size // overlaps)) + 1
        work = progress.RATES["drums"] * wave.shape[1] / SAMPLE_RATE
        with progress.track(self.model, calls, work):
            pieces, _ = demix_track(self.config, self.model, wave, self.device)
        return {NAMES[name]: torch.from_numpy(x.copy()) for name, x in pieces.items()}


class DrumSep:
    def __init__(self, device: str):
        checkpoint, config = (weights.fetch(f, "drumsep-6stem") for f in weights.DRUMSEP)
        engine = MDX23CInference(config_path=config, device=device, model_name="drumsep-6stem")
        # Loaded here instead of by the library so the checkpoint cannot execute code
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        engine.model.load_state_dict(state.get("state_dict", state))
        engine.model.to(engine.device).eval()
        self.engine = engine

    def separate(self, wave: torch.Tensor) -> dict[str, torch.Tensor]:
        with warnings.catch_warnings():
            # deprecation warning inside mdxnet-infer; torch is pinned in uv.lock
            warnings.filterwarnings("ignore", message="stft with return_complex=False")
            pieces = self.engine.separate(wave.numpy().T, sample_rate=SAMPLE_RATE)
        return {NAMES[name]: torch.from_numpy(x.T.copy()) for name, x in pieces.items()}


def load_model(method: str, device: str):
    return (HTRoformerDrums if method == "htroformer" else DrumSep)(device)


def separate(engine, wave: torch.Tensor) -> dict[str, torch.Tensor]:
    """Split the drum stem (2, samples) into pieces."""
    return engine.separate(wave)
