"""Stage 1, best quality: one RoFormer model per instrument where there is one.

- vocals: Mel-Band RoFormer by Kimberley Jensen
- guitar: Mel-Band RoFormer by becruily
- drums, bass, piano: BS-RoFormer SW (6 stems)

`other` is what remains of the mix, so the six stems add up to the original.
"""

from importlib.resources import files
from pathlib import Path

import torch
import yaml
from bs_roformer import BSRoformer, demix_track
from mel_band_roformer import MelBandRoformer
from mel_band_roformer import demix_track as demix_track_melband
from ml_collections import ConfigDict

from . import progress, weights
from .audio import SAMPLE_RATE


class _Loader(yaml.SafeLoader):
    """Safe YAML loader that also accepts the tuples used by these configs."""


_Loader.add_constructor(
    "tag:yaml.org,2002:python/tuple", lambda loader, node: tuple(loader.construct_sequence(node))
)


def _read_config(path: Path) -> ConfigDict:
    return ConfigDict(yaml.load(path.read_text(), Loader=_Loader))


def _build(network, config: ConfigDict, checkpoint: Path, device: str):
    # the model classes require tuples where YAML gives lists
    options = {k: tuple(v) if isinstance(v, list) else v for k, v in config.model.items()}
    model = network(**options)
    # weights_only so that the checkpoint cannot execute code
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("state_dict", state))
    return model.to(device).eval()


class Ensemble:
    def __init__(self, device: str):
        self.device = device
        config = _read_config(files("bs_roformer") / "configs" / "BS-Rofo-SW-Fixed.yaml")
        checkpoint = weights.fetch(weights.BS_ROFORMER_SW, "bs-roformer-sw")
        self.six_stems = (config, _build(BSRoformer, config, checkpoint, device))

        config = _read_config(
            files("mel_band_roformer") / "configs" / "config_vocals_mel_band_roformer.yaml"
        )
        checkpoint = weights.fetch(weights.VOCALS, "melband-vocals")
        self.vocals = (config, _build(MelBandRoformer, config, checkpoint, device))

        checkpoint, config_file = (weights.fetch(f, "melband-guitar") for f in weights.GUITAR)
        config = _read_config(config_file)
        self.guitar = (config, _build(MelBandRoformer, config, checkpoint, device))

    def separate(self, wave: torch.Tensor) -> dict[str, torch.Tensor]:
        """Separate `wave` (2, samples) and return {stem name: wave}."""

        def run(demix, pair, name):
            config, model = pair
            chunk_size = getattr(config.inference, "chunk_size", None) or config.audio.chunk_size
            calls = progress.chunks(wave.shape[1], chunk_size, config.inference.num_overlap)
            work = progress.RATES[name] * wave.shape[1] / SAMPLE_RATE
            with progress.track(model, calls, work):
                output, _ = demix(config, model, wave, self.device)
            return {name.lower(): torch.from_numpy(x.copy()) for name, x in output.items()}

        six = run(demix_track, self.six_stems, "bs-roformer")
        stems = {name: six[name] for name in ("drums", "bass", "piano")}
        stems["vocals"] = run(demix_track_melband, self.vocals, "vocals")["vocals"]
        stems["guitar"] = run(demix_track_melband, self.guitar, "guitar")["guitar"]
        stems["other"] = wave - sum(stems.values())
        return stems
