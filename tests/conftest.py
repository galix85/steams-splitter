import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def logs(tmp_path, monkeypatch):
    """Tests write their logs in their own folder, not in the project."""
    monkeypatch.setenv("SEPARATOR_LOGS", str(tmp_path / "logs"))
    monkeypatch.delenv("SEPARATOR_LOG", raising=False)
    return tmp_path / "logs"
