"""Which PyTorch each system installs, read from uv.lock."""

import tomllib
from pathlib import Path

import pytest
from packaging.markers import Marker

LOCK = tomllib.loads((Path(__file__).parent.parent / "uv.lock").read_text(encoding="utf-8"))


def torch_for(system, machine):
    """The torch entries of the project that apply to a system."""
    env = {"sys_platform": system, "platform_machine": machine}
    project = next(p for p in LOCK["package"] if p["name"] == "separator")
    return [d for d in project["dependencies"]
            if d["name"] == "torch" and Marker(d.get("marker", "python_version >= '3'")).evaluate(env)]


def test_windows_gets_the_cuda_build():
    [torch] = torch_for("win32", "AMD64")
    assert torch["source"]["registry"] == "https://download.pytorch.org/whl/cu132"
    assert torch["version"].endswith("+cu132")


@pytest.mark.parametrize("system,machine", [
    ("darwin", "arm64"), ("darwin", "x86_64"), ("linux", "x86_64"), ("win32", "ARM64"),
])
def test_other_systems_still_use_pypi(system, machine):
    [torch] = torch_for(system, machine)
    assert torch["source"]["registry"] == "https://pypi.org/simple"
