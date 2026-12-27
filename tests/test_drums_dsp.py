import numpy as np
import pytest
import torch

from separator import drums_dsp
from synthetic_audio import drum_pieces


@pytest.fixture(scope="module")
def mix():
    x = torch.from_numpy(sum(drum_pieces(8.0).values()).astype(np.float32))
    return torch.stack([x, 0.5 * x])


def test_pieces_add_up_to_the_input(mix):
    pieces = drums_dsp.separate(mix)
    assert tuple(pieces) == drums_dsp.PIECES
    assert torch.allclose(sum(pieces.values()), mix, atol=1e-4)


def test_kick_goes_to_its_piece(mix):
    kick = drum_pieces(8.0)["kick"]
    estimate = drums_dsp.separate(mix)["kick"][0].numpy()
    assert np.corrcoef(estimate, kick)[0, 1] > 0.9


@pytest.mark.parametrize("samples", [100, 4410])
def test_silence_and_short_audio(samples):
    pieces = drums_dsp.separate(torch.zeros(2, samples))
    for x in pieces.values():
        assert x.shape == (2, samples)
        assert torch.all(x == 0)
