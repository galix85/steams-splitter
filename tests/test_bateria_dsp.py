import numpy as np
import pytest
import torch

from audio_sintetico import piezas_bateria
from separador import bateria_dsp


@pytest.fixture(scope="module")
def mezcla():
    x = torch.from_numpy(sum(piezas_bateria(8.0).values()).astype(np.float32))
    return torch.stack([x, 0.5 * x])


def test_las_piezas_suman_la_entrada(mezcla):
    piezas = bateria_dsp.separar(mezcla)
    assert tuple(piezas) == bateria_dsp.PIEZAS
    assert torch.allclose(sum(piezas.values()), mezcla, atol=1e-4)


def test_el_bombo_va_a_su_pieza(mezcla):
    bombo = piezas_bateria(8.0)["bombo"]
    estimado = bateria_dsp.separar(mezcla)["bombo"][0].numpy()
    assert np.corrcoef(estimado, bombo)[0, 1] > 0.9


@pytest.mark.parametrize("muestras", [100, 4410])
def test_silencio_y_audios_cortos(muestras):
    piezas = bateria_dsp.separar(torch.zeros(2, muestras))
    for x in piezas.values():
        assert x.shape == (2, muestras)
        assert torch.all(x == 0)
