import torch

from separator import audio, cli, demix, report


def fake(monkeypatch, separate):
    monkeypatch.setattr(demix, "load_model", lambda *args: None)
    monkeypatch.setattr(demix, "separate", separate)


def run(tmp_path):
    audio.save(torch.zeros(2, 44100), tmp_path / "My song.wav")
    return cli.main([str(tmp_path / "My song.wav"), "-o", str(tmp_path / "out"),
                     "--model", "htdemucs_6s", "--device", "cpu"])


def read(tmp_path):
    return (tmp_path / "out" / "My song" / "report.txt").read_text(encoding="utf-8")


def test_report_of_a_separated_song(tmp_path, monkeypatch):
    fake(monkeypatch, lambda model, wave, *args: {"vocals": wave, "bass": wave})
    assert run(tmp_path) == 0
    text = read(tmp_path)
    for expected in ("My song.wav (0:01)", "Result:      OK", "Mode:        Fast",
                     "Demucs htdemucs_6s", "Processor (cpu)", "Time:", "vocals, bass", "Log:"):
        assert expected in text


def test_report_of_a_failure(tmp_path, monkeypatch):
    def fail(*args):
        raise OSError("no space left")

    fake(monkeypatch, fail)
    assert run(tmp_path) == 1
    assert "Result:      FAILED\nReason:      no space left" in read(tmp_path)


def test_time_with_drums(tmp_path):
    report.write(tmp_path, "a.wav", "OK", "best", "htroformer", tmp_path / "a.log",
                 stems_seconds=785, drums_seconds=163)
    text = (tmp_path / "report.txt").read_text()
    assert "Time:        15 min 48 s (stems 13 min 05 s, drums 2 min 43 s)" in text
