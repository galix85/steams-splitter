"""Download and verification of model weights.

This repository contains no weights. Each file is downloaded to the user's machine
and checked against a pinned sha256 before it is loaded.
"""

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from tqdm import tqdm

from . import progress


class IntegrityError(RuntimeError):
    """The downloaded file does not match the expected sha256."""


@dataclass(frozen=True)
class WeightFile:
    url: str
    sha256: str

    @property
    def name(self) -> str:
        return self.url.rsplit("/", 1)[-1]


def _hf(repo: str, revision: str, name: str, sha256: str) -> WeightFile:
    return WeightFile(f"https://huggingface.co/adefossez/{repo}/resolve/{revision}/{name}", sha256)


_REV_6S = "3c5ee475be622df764938de97e4281a7b07ffa58"
_REV_FT = "d74ac89c3a1e874fc78f152555cf4d8533f06cd4"

DEMUCS: dict[str, tuple[WeightFile, ...]] = {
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


# The original hosting (github.com/jarredou/models) no longer exists: this is the
# copy published by the mdxnet-infer package. See README, "Models and licenses".
_DRUMSEP_URL = (
    "https://github.com/openmirlab/mdxnet-infer/releases/download/weights-drumsep-v1/"
    "aufr33-jarredou_DrumSep_model_mdx23c_ep_141_sdr_10.8059"
)
DRUMSEP = (
    WeightFile(f"{_DRUMSEP_URL}.ckpt",
            "d2a4aa53eb584d21eead358a4e66d1882ad182911be018f052b5da73be9096d0"),
    WeightFile(f"{_DRUMSEP_URL}.yaml",
            "17d1649a227f841165bdb4c11a42082898192a1ea3ceab7e7e0b9293d6589dd6"),
)


# Models of the `best` preset, at pinned revisions. See README, "Models and licenses".
# The original BS-RoFormer SW repository (jarredou) is no longer reachable: this is a
# mirror, with the same sha256 as published for the original.
BS_ROFORMER_SW = WeightFile(
    "https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed/resolve/"
    "a443a2985534b3bc815ef54a5d446c6a0390f974/BS-Rofo-SW-Fixed.ckpt",
    "24e7d35ee9c64415673d3fd33e06a67cac2c103c5df6267ba1576459c775916e",
)
VOCALS = WeightFile(
    "https://huggingface.co/KimberleyJSN/melbandroformer/resolve/"
    "ac9b0614ab3cd7f77219e18ba494dfd93956c348/MelBandRoformer.ckpt",
    "87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e",
)
_GUITAR_URL = (
    "https://huggingface.co/becruily/mel-band-roformer-guitar/resolve/"
    "dfa90f7a2bc7cedd6be86606584ae4a96ac44e9e"
)
GUITAR = (
    WeightFile(f"{_GUITAR_URL}/becruily_guitar.ckpt",
               "83472bbf125774af5282d2e0b86df89eaf2dd45e8a4ec8d68e820ebf3e42a83c"),
    WeightFile(f"{_GUITAR_URL}/config_guitar_becruily.yaml", "b681c3f886251b04b666b3f06e87ce65d7ec610e40b5d75915c01782e5444b0e"),
)


# Drum pieces, mirrored at a pinned revision. Its author forbids commercial use.
HTROFORMER_DRUMS = WeightFile(
    "https://huggingface.co/noblebarkrr/mvsepless_resources/resolve/"
    "426e5313ae90bec5840bbe9930217dee1235e36b/bs_roformer/htr_drumsep.ckpt",
    "23e34eaffef9960df0ab7269aa219a80ddbd3acabf68c1cd868337dbe918b96f",
)


def cache_dir() -> Path:
    custom = os.environ.get("SEPARATOR_CACHE")
    return Path(custom).expanduser() if custom else Path.home() / ".cache" / "separator"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(file: WeightFile, group: str) -> Path:
    """Return the local path of `file`, downloading it if needed."""
    target = cache_dir() / group / file.name
    if target.exists():
        if sha256_of(target) == file.sha256:
            return target
        print(f"{target.name}: the local copy does not match, downloading again")
        target.unlink()

    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    print(f"Downloading {file.url}")
    try:
        with urllib.request.urlopen(file.url, timeout=60) as source, open(partial, "wb") as f:
            total = int(source.headers.get("Content-Length") or 0) or None
            with tqdm(total=total, unit="B", unit_scale=True) as bar:
                received, shown = 0, -1
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    f.write(block)
                    bar.update(len(block))
                    received += len(block)
                    percent = received * 100 // total if total else 0
                    if percent != shown:
                        shown = percent
                        progress.emit("download", group, percent)
        actual = sha256_of(partial)
        if actual != file.sha256:
            raise IntegrityError(f"{file.name}: expected sha256 {file.sha256}, got {actual}")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target
