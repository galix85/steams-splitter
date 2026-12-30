"""Device selection, with the graphics card faked so it runs on any computer."""

import platform

import pytest
import torch

from separator import device


def fake(monkeypatch, cuda, mps=False, card=(8, 6), built=("sm_75", "sm_86", "sm_90a")):
    monkeypatch.setattr(platform, "machine", lambda: "arm64")  # MPS needs Apple Silicon
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: card)
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: list(built))


def test_uses_the_nvidia_card(monkeypatch):
    fake(monkeypatch, cuda=True)
    assert device.choose() == "cuda"
    assert device.choose("cuda") == "cuda"


def test_a_card_newer_than_the_build_is_used(monkeypatch):
    fake(monkeypatch, cuda=True, card=(12, 0))
    assert device.choose() == "cuda"


def test_an_old_card_falls_back_to_the_processor(monkeypatch, capsys):
    fake(monkeypatch, cuda=True, card=(6, 1))
    assert device.choose() == "cpu"
    assert "too old" in capsys.readouterr().out
    with pytest.raises(RuntimeError):
        device.choose("cuda")


def test_without_a_card(monkeypatch, capsys):
    fake(monkeypatch, cuda=False)
    assert device.choose() == "cpu"
    assert capsys.readouterr().out == ""
    fake(monkeypatch, cuda=False, mps=True)
    assert device.choose() == "mps"
