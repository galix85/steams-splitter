"""Fase 2, opción B: separar la batería con procesado de señal, sin IA ni pesos.

Factorización no negativa (NMF) del espectrograma: cada grupo de piezas parte de
una banda de frecuencias y el algoritmo ajusta a la grabación su forma y sus
golpes. Después, los platos se separan del hi-hat por duración: lo que se apaga
enseguida es hi-hat y lo que se sostiene, plato. No distingue ride de crash.

Cada pieza es una máscara sobre la entrada, así que las cinco suman el original.
"""

import torch

PIEZAS = ("bombo", "caja", "toms", "hihat", "platos")

N_FFT = 2048
SALTO = 512
ITERACIONES = 100

# grupo: (componentes, frecuencia mínima, máxima) en Hz
_GRUPOS = {
    "bombo": (2, 25, 130),
    "caja": (4, 150, 9000),
    "toms": (3, 80, 450),
    "metal": (5, 3000, 20000),
}
_VENTANA_SOSTENIDO = 13  # fotogramas, unos 150 ms


def _plantillas(frecuencias: torch.Tensor, azar: torch.Generator):
    columnas, grupos = [], []
    for grupo, (componentes, minima, maxima) in _GRUPOS.items():
        banda = ((frecuencias >= minima) & (frecuencias <= maxima)).float()
        for _ in range(componentes):
            ruido = 0.5 + torch.rand(len(frecuencias), generator=azar)
            columnas.append(banda * ruido + 1e-4)
            grupos.append(grupo)
    return torch.stack(columnas, 1), grupos


def _factorizar(v: torch.Tensor, w: torch.Tensor, azar: torch.Generator):
    """NMF con divergencia de Kullback-Leibler: v ≈ w @ h."""
    h = torch.rand(w.shape[1], v.shape[1], generator=azar) + 0.1
    for _ in range(ITERACIONES):
        h *= (w.T @ (v / (w @ h + 1e-9))) / (w.sum(0)[:, None] + 1e-9)
        w *= ((v / (w @ h + 1e-9)) @ h.T) / (h.sum(1)[None, :] + 1e-9)
    return w, h


def _sostenido(x: torch.Tensor) -> torch.Tensor:
    """Apertura morfológica en el tiempo: elimina los golpes breves de cada banda."""
    medio = _VENTANA_SOSTENIDO // 2

    def maximo(y):
        return torch.nn.functional.max_pool1d(y, _VENTANA_SOSTENIDO, 1, medio)

    minimo = -maximo(-x[None])
    return torch.minimum(maximo(minimo)[0], x)


def separar(onda: torch.Tensor) -> dict[str, torch.Tensor]:
    """Separa el stem de batería (2, muestras) en piezas."""
    muestras = onda.shape[1]
    ventana = torch.hann_window(N_FFT)
    # con audios muy cortos la transformada necesita relleno
    relleno = torch.nn.functional.pad(onda, (0, max(0, N_FFT - muestras)))
    espectro = torch.stft(relleno, N_FFT, SALTO, window=ventana, return_complex=True)
    v = espectro.abs().mean(0)

    azar = torch.Generator().manual_seed(0)
    frecuencias = torch.linspace(0, 22_050, v.shape[0])
    w, grupos = _plantillas(frecuencias, azar)
    w, h = _factorizar(v / (v.max() + 1e-9), w, azar)

    modelo = {}
    for grupo in _GRUPOS:
        indices = [i for i, g in enumerate(grupos) if g == grupo]
        modelo[grupo] = w[:, indices] @ h[indices]
    metal = modelo.pop("metal")
    modelo["platos"] = _sostenido(metal)
    modelo["hihat"] = metal - modelo["platos"]

    total = sum(m**2 for m in modelo.values())
    piezas = {}
    for nombre in PIEZAS:
        mascara = torch.where(total > 0, modelo[nombre] ** 2 / total, 1 / len(PIEZAS))
        audio = torch.istft(espectro * mascara, N_FFT, SALTO, window=ventana,
                            length=relleno.shape[1])
        piezas[nombre] = audio[:, :muestras]
    return piezas
