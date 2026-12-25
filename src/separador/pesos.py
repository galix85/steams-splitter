"""Descarga y verificación de los pesos de los modelos.

Este repositorio no contiene pesos. Cada fichero se descarga en el equipo del
usuario y se comprueba contra un sha256 fijado antes de cargarlo.
"""

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm


class ErrorDeIntegridad(RuntimeError):
    """El fichero descargado no coincide con el sha256 esperado."""


@dataclass(frozen=True)
class Fichero:
    url: str
    sha256: str

    @property
    def nombre(self) -> str:
        return self.url.rsplit("/", 1)[-1]


def _hf(repo: str, revision: str, nombre: str, sha256: str) -> Fichero:
    return Fichero(f"https://huggingface.co/adefossez/{repo}/resolve/{revision}/{nombre}", sha256)


_REV_6S = "3c5ee475be622df764938de97e4281a7b07ffa58"
_REV_FT = "d74ac89c3a1e874fc78f152555cf4d8533f06cd4"

DEMUCS: dict[str, tuple[Fichero, ...]] = {
    "htdemucs_6s": (
        _hf("HTDemucs-6s", _REV_6S, "5c90dfd2.safetensors",
            "d2a1745f0744721f6b8ca5bf469b67c651ea5ed1b52998cab033b2158609d411"),
    ),
    "htdemucs_ft": (
        _hf("HTDemucs-ft", _REV_FT, "f7e0c4bc.safetensors",
            "2c85ab3c62dd6edd8e0b965e38b16fd1cdde357cc25de6b6bc9ce7c83f60925f"),
        _hf("HTDemucs-ft", _REV_FT, "d12395a8.safetensors",
            "5b01a97567ae9a3178a6236fb520251045c03eb8834bc8c24a4eec11d6c8fb56"),
        _hf("HTDemucs-ft", _REV_FT, "92cfc3b6.safetensors",
            "a241863551f30d01c42bd7b97da40839922ead3acb0f1fcab25682f55b4eeb59"),
        _hf("HTDemucs-ft", _REV_FT, "04573f0d.safetensors",
            "68854b0d7c2b3274723b5761f6fd9f5aec5f1bcd3f0de7c1669546fdb7871b7c"),
    ),
}


# El alojamiento original (github.com/jarredou/models) ya no existe: esta es la
# copia que publica el paquete mdxnet-infer. Ver README, "Modelos y licencias".
_DRUMSEP_URL = (
    "https://github.com/openmirlab/mdxnet-infer/releases/download/weights-drumsep-v1/"
    "aufr33-jarredou_DrumSep_model_mdx23c_ep_141_sdr_10.8059"
)
DRUMSEP = (
    Fichero(f"{_DRUMSEP_URL}.ckpt",
            "d2a4aa53eb584d21eead358a4e66d1882ad182911be018f052b5da73be9096d0"),
    Fichero(f"{_DRUMSEP_URL}.yaml",
            "17d1649a227f841165bdb4c11a42082898192a1ea3ceab7e7e0b9293d6589dd6"),
)


def carpeta_cache() -> Path:
    propia = os.environ.get("SEPARADOR_CACHE")
    return Path(propia).expanduser() if propia else Path.home() / ".cache" / "separador"


def sha256_de(ruta: Path) -> str:
    resumen = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1024 * 1024), b""):
            resumen.update(bloque)
    return resumen.hexdigest()


def obtener(fichero: Fichero, grupo: str) -> Path:
    """Devuelve la ruta local de `fichero`, descargándolo si hace falta."""
    destino = carpeta_cache() / grupo / fichero.nombre
    if destino.exists():
        if sha256_de(destino) == fichero.sha256:
            return destino
        print(f"{destino.name}: la copia local no coincide, se vuelve a descargar")
        destino.unlink()

    destino.parent.mkdir(parents=True, exist_ok=True)
    parcial = destino.with_name(destino.name + ".part")
    print(f"Descargando {fichero.url}")
    try:
        with urllib.request.urlopen(fichero.url, timeout=60) as origen, open(parcial, "wb") as f:
            total = int(origen.headers.get("Content-Length") or 0) or None
            with tqdm(total=total, unit="B", unit_scale=True) as barra:
                for bloque in iter(lambda: origen.read(1024 * 1024), b""):
                    f.write(bloque)
                    barra.update(len(bloque))
        real = sha256_de(parcial)
        if real != fichero.sha256:
            raise ErrorDeIntegridad(
                f"{fichero.nombre}: sha256 esperado {fichero.sha256}, obtenido {real}"
            )
        parcial.replace(destino)
    finally:
        parcial.unlink(missing_ok=True)
    return destino
