import sys
from pathlib import Path

import pytest

from separator import cli, demix, runlog


def test_a_run_writes_one_log(logs, tmp_path, monkeypatch, capsys):
    def fail(*args):
        print("@total 1 1")
        print("\rbar 10%\rbar 100%", file=sys.stderr)
        raise OSError(f"cannot read {Path.home()}/model.ckpt")

    monkeypatch.setattr(demix, "load_model", fail)
    assert cli.main([str(tmp_path / "My song.wav"), "--device", "cpu"]) == 1
    [log] = logs.glob("*.log")
    text = log.read_text(encoding="utf-8")
    assert "device: cpu" in text and "songs: My song.wav | model: best" in text
    assert "BS-RoFormer SW" in text and "result: FAILED" in text
    assert "Error: cannot read ~" in text and "run ended after" in text
    assert "bar 100%" in text and "bar 10%" not in text
    assert "@total" not in text and str(Path.home()) not in text
    # the terminal still shows everything
    assert "@total" in capsys.readouterr().out


def test_an_unexpected_error_is_kept(logs):
    with pytest.raises(ZeroDivisionError):
        with runlog.record(runlog.new_path(), "cpu", "options"):
            1 / 0
    [log] = logs.glob("*.log")
    assert "ZeroDivisionError" in log.read_text(encoding="utf-8")


def test_a_log_that_cannot_be_written_is_ignored(tmp_path):
    (tmp_path / "file").write_text("")
    runlog.write(tmp_path / "file" / "run.log", "text")
