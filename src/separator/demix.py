"""Stage 1: main separation, with RoFormer models (`best`) or Demucs."""

import contextlib
import math
import random

import torch
from demucs.apply import BagOfModels, apply_model
from demucs.hf import load_safetensors_model

from . import progress, roformer, weights
from .audio import SAMPLE_RATE

MODELS = ("best", *weights.DEMUCS)
DEFAULT_MODEL = "best"


def load_model(name: str, device: str = "cpu"):
    if name == "best":
        return roformer.Ensemble(device)
    models = [load_safetensors_model(weights.fetch(f, name)) for f in weights.DEMUCS[name]]
    # htdemucs_ft is four networks, each specialized in one source
    matrix = None
    if len(models) > 1:
        matrix = [[float(i == j) for j in range(len(models))] for i in range(len(models))]
    bag = BagOfModels(models, matrix)
    bag.eval()
    return bag


@contextlib.contextmanager
def _demucs_progress(bag, length: int, shifts: int):
    name = "htdemucs_ft" if len(bag.models) > 1 else "htdemucs_6s"
    work = progress.RATES[name] * length / SAMPLE_RATE / len(bag.models)
    with contextlib.ExitStack() as stack:
        for model in bag.models:
            stride = int(0.75 * float(model.segment) * SAMPLE_RATE)
            calls = math.ceil(length / stride) * max(shifts, 1)
            stack.enter_context(progress.track(model, calls, work))
        yield


def separate(
    model, wave: torch.Tensor, device: str, shifts: int = 1
) -> dict[str, torch.Tensor]:
    """Separate `wave` (2, samples) and return {stem name: wave}."""
    if isinstance(model, roformer.Ensemble):
        return model.separate(wave)
    reference = wave.mean(0)
    mean = reference.mean()
    scale = reference.std() + 1e-8
    random.seed(0)  # Demucs shifts are random: this makes the result repeatable
    with torch.no_grad(), _demucs_progress(model, wave.shape[1], shifts):
        output = apply_model(
            model,
            ((wave - mean) / scale)[None],
            shifts=shifts,
            split=True,
            overlap=0.25,
            progress=True,
            device=device,
        )[0]
    output = output * scale + mean
    return {source: output[i].cpu() for i, source in enumerate(model.sources)}
