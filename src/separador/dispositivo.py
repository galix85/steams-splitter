"""Elección del dispositivo: CUDA, Apple Silicon (MPS) o CPU."""

import torch

OPCIONES = ("auto", "cuda", "mps", "cpu")


def disponible(nombre: str) -> bool:
    if nombre == "cuda":
        return torch.cuda.is_available()
    if nombre == "mps":
        return torch.backends.mps.is_available()
    return nombre == "cpu"


def elegir(preferido: str = "auto") -> str:
    if preferido == "auto":
        return next(d for d in ("cuda", "mps", "cpu") if disponible(d))
    if not disponible(preferido):
        raise RuntimeError(f"el dispositivo '{preferido}' no está disponible en este equipo")
    return preferido
