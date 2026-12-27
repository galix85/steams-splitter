import hashlib

import pytest

from separator import weights


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setenv("SEPARATOR_CACHE", str(tmp_path / "cache"))
    origin = tmp_path / "model.bin"
    origin.write_bytes(b"weights" * 1000)
    return weights.WeightFile(origin.as_uri(), hashlib.sha256(origin.read_bytes()).hexdigest())


def test_downloads_and_verifies(source):
    path = weights.fetch(source, "m")
    assert weights.sha256_of(path) == source.sha256


def test_replaces_a_corrupt_local_copy(source):
    path = weights.fetch(source, "m")
    path.write_bytes(b"tampered")
    assert weights.sha256_of(weights.fetch(source, "m")) == source.sha256


def test_rejects_a_wrong_sha256_and_leaves_nothing(source):
    bad = weights.WeightFile(source.url, "0" * 64)
    with pytest.raises(weights.IntegrityError):
        weights.fetch(bad, "m")
    assert list((weights.cache_dir() / "m").iterdir()) == []


def test_all_weights_have_a_full_sha256():
    for files in (*weights.DEMUCS.values(), weights.DRUMSEP):
        for f in files:
            assert len(f.sha256) == 64 and int(f.sha256, 16) >= 0
            assert f.url.startswith("https://")
