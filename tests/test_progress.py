import torch

from separator import progress


def test_reports_each_chunk_up_to_the_total(monkeypatch, capsys):
    monkeypatch.setenv("SEPARATOR_PROGRESS", "1")
    progress.start(10, "best", True)
    model = torch.nn.Identity()
    with progress.track(model, 2, 4.0):
        for _ in range(3):  # one call more than expected must not overshoot
            model(torch.zeros(1))
    model(torch.zeros(1))  # the hook is gone
    assert capsys.readouterr().out.split("\n") == ["@total 39.6 10", "@done 2.0", "@done 4.0", ""]


def test_silent_from_the_command_line(monkeypatch, capsys):
    monkeypatch.delenv("SEPARATOR_PROGRESS", raising=False)
    progress.start(10, "best", False)
    assert capsys.readouterr().out == ""
