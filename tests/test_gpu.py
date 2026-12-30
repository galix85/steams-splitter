"""On a computer with an NVIDIA card: the card is really used. Skipped elsewhere."""

import shutil

import pytest
import torch

from separator import device

pytestmark = pytest.mark.skipif(not shutil.which("nvidia-smi"), reason="no NVIDIA card here")


def test_the_card_is_used():
    assert torch.version.cuda, "this PyTorch build has no CUDA"
    assert device.choose() == "cuda", "update the NVIDIA driver, or the card is too old"
    a = torch.rand(256, 256, device="cuda")
    assert torch.allclose((a @ a).cpu(), a.cpu() @ a.cpu(), rtol=1e-4)
