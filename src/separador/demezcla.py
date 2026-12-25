"""Fase 1: separación principal con Demucs."""

import random

import torch
from demucs.apply import BagOfModels, apply_model
from demucs.hf import load_safetensors_model

from . import pesos

MODELOS = tuple(pesos.DEMUCS)
MODELO_POR_DEFECTO = "htdemucs_6s"

NOMBRES = {
    "vocals": "voz",
    "drums": "bateria",
    "bass": "bajo",
    "guitar": "guitarra",
    "piano": "piano",
    "other": "otros",
}


def cargar_modelo(nombre: str) -> BagOfModels:
    modelos = [
        load_safetensors_model(pesos.obtener(f, nombre)) for f in pesos.DEMUCS[nombre]
    ]
    # htdemucs_ft son cuatro redes, cada una especializada en una fuente
    matriz = None
    if len(modelos) > 1:
        matriz = [[float(i == j) for j in range(len(modelos))] for i in range(len(modelos))]
    bolsa = BagOfModels(modelos, matriz)
    bolsa.eval()
    return bolsa


def separar(
    modelo: BagOfModels, onda: torch.Tensor, dispositivo: str, pasadas: int = 1
) -> dict[str, torch.Tensor]:
    """Separa `onda` (2, muestras) y devuelve {nombre del stem: onda}."""
    referencia = onda.mean(0)
    media = referencia.mean()
    escala = referencia.std() + 1e-8
    random.seed(0)  # los desplazamientos de Demucs son aleatorios: así se repite el resultado
    with torch.no_grad():
        salida = apply_model(
            modelo,
            ((onda - media) / escala)[None],
            shifts=pasadas,
            split=True,
            overlap=0.25,
            progress=True,
            device=dispositivo,
        )[0]
    salida = salida * escala + media
    return {NOMBRES[fuente]: salida[i].cpu() for i, fuente in enumerate(modelo.sources)}
