"""Intel Macs, checked from any computer."""

import platform
import tomllib
from pathlib import Path

import pytest
import torch
from packaging.markers import Marker
from packaging.version import Version

from separator import device

LOCK = tomllib.loads((Path(__file__).parent.parent / "uv.lock").read_text(encoding="utf-8"))
INTEL = {"sys_platform": "darwin", "platform_machine": "x86_64"}


@pytest.mark.parametrize("name,limit", [("llvmlite", "0.46"), ("numba", "0.63")])
def test_locked_version_is_ready_made_for_intel(name, limit):
    """Newer releases would be compiled on the user's computer, and that fails."""
    [package] = [p for p in LOCK["package"] if p["name"] == name and any(
        Marker(m).evaluate(INTEL) for m in p.get("resolution-markers", []))]
    assert Version(package["version"]) < Version(limit)
    assert any("macosx" in w["url"] and "x86_64" in w["url"] for w in package["wheels"])


def test_sphn_is_not_installed_on_intel():
    [demucs] = [p for p in LOCK["package"] if p["name"] == "demucs"]
    [sphn] = [d for d in demucs["dependencies"] if d["name"] == "sphn"]
    assert not Marker(sphn["marker"]).evaluate(INTEL)


def test_intel_uses_the_processor(monkeypatch):
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    assert device.choose() == "cpu"
    with pytest.raises(RuntimeError):
        device.choose("mps")
