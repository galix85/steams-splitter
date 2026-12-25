"""Fase 2: separación de la batería en piezas con DrumSep (MDX23C)."""

import warnings

import torch
from mdxnet_infer import MDX23CInference

from . import pesos
from .audio import FRECUENCIA

NOMBRES = {
    "kick": "bombo",
    "snare": "caja",
    "toms": "toms",
    "hh": "hihat",
    "ride": "ride",
    "crash": "crash",
}


def cargar_modelo(dispositivo: str) -> MDX23CInference:
    checkpoint, config = (pesos.obtener(f, "drumsep-6stem") for f in pesos.DRUMSEP)
    motor = MDX23CInference(config_path=config, device=dispositivo, model_name="drumsep-6stem")
    # Se cargan aquí y no con la librería para impedir que el checkpoint ejecute código
    estado = torch.load(checkpoint, map_location="cpu", weights_only=True)
    motor.model.load_state_dict(estado.get("state_dict", estado))
    motor.model.to(motor.device).eval()
    return motor


def separar(motor: MDX23CInference, onda: torch.Tensor) -> dict[str, torch.Tensor]:
    """Separa el stem de batería (2, muestras) en piezas."""
    with warnings.catch_warnings():
        # aviso de obsolescencia dentro de mdxnet-infer; torch está fijado en uv.lock
        warnings.filterwarnings("ignore", message="stft with return_complex=False")
        piezas = motor.separate(onda.numpy().T, sample_rate=FRECUENCIA)
    return {NOMBRES[nombre]: torch.from_numpy(x.T.copy()) for nombre, x in piezas.items()}
