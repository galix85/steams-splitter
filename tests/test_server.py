import json
import sys
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
import soundfile

from separator import server

# stands in for the command line: writes two stems and one drum piece
FAKE = """
import sys, pathlib, numpy, soundfile
target = pathlib.Path(sys.argv[1]) / pathlib.Path(sys.argv[2]).stem
(target / "drums").mkdir(parents=True)
for name in ("vocals", "drums", "drums/kick"):
    soundfile.write(target / f"{name}.wav", numpy.full((4410, 2), 1.05), 44100, subtype="FLOAT")
print("@total 2.0 0.1")
print("@done 1.0")
print("x: 0.1 s of audio in 0.1 s")
"""


@pytest.fixture
def app(tmp_path):
    build = lambda song, output, model, drums: [sys.executable, "-c", FAKE, str(output), str(song)]
    app = server.Server(0, tmp_path / "data", tmp_path / "output", build)
    threading.Thread(target=app.serve_forever, daemon=True).start()
    yield app
    app.shutdown()
    app.server_close()


def request(app, path, body=None, headers=None):
    url = f"http://127.0.0.1:{app.server_address[1]}{path}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, body, headers or {})) as reply:
            return reply.status, reply.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def upload(app, name="My song.wav", token=None):
    return request(app, f"/api/job?name={name.replace(' ', '%20')}&drums=1", b"audio",
                   {"X-Token": token or app.token})


def test_upload_separate_and_download(app):
    assert upload(app)[0] == 200
    app.job.thread.join(timeout=30)
    status = json.loads(request(app, "/api/job")[1])
    assert status["stage"] == "done"
    assert [t["key"] for t in status["tracks"]] == ["vocals", "drums", "drums-kick"]
    assert status["expected"] == 2.0 and status["fraction"] == 0.5
    assert request(app, "/wav/drums-kick")[0] == 200
    code, preview = request(app, "/preview/vocals")
    assert code == 200 and preview[:4] == b"fLaC"
    data, _ = soundfile.read(app.job.tracks[0]["preview"])
    assert np.abs(data).max() < 1


def test_the_log_says_how_each_run_ended(app, logs):
    upload(app)
    app.job.thread.join(timeout=30)
    app.build = lambda *args: [sys.executable, "-c", "print('boom'); raise SystemExit(3)"]
    upload(app)
    app.job.thread.join(timeout=30)
    first, second = sorted(logs.glob("*.log"))
    assert "result from the page: OK (exit code 0)" in first.read_text()
    assert "result from the page: FAILED (exit code 3)" in second.read_text() and "boom" in second.read_text()
    # the second run crashed before writing its report: the server writes it
    assert "FAILED" in (app.job.target / "report.txt").read_text()


def test_second_upload_keeps_the_first(app):
    upload(app)
    app.job.thread.join(timeout=30)
    upload(app)
    app.job.thread.join(timeout=30)
    assert sorted(p.name for p in app.data.iterdir()) == ["My song (2).wav", "My song.wav"]


def test_rejects_other_sites_and_files(app):
    assert upload(app, token="wrong")[0] == 403
    assert request(app, "/api/job", headers={"Host": "evil.example"})[0] == 403
    assert upload(app, "notes.txt")[0] == 400
    assert request(app, "/wav/..%2F..%2Fpyproject.toml")[0] == 404


def test_cancel_stops_the_separation(app):
    app.build = lambda *args: [sys.executable, "-c", "import time; time.sleep(60)"]
    upload(app)
    assert request(app, "/api/cancel", b"", {"X-Token": app.token})[0] == 200
    app.job.thread.join(timeout=30)
    assert json.loads(request(app, "/api/job")[1])["stage"] == "cancelled"


def test_chosen_folder_receives_the_tracks_without_replacing(app, tmp_path):
    chosen = tmp_path / "elsewhere"
    (chosen / "My song").mkdir(parents=True)
    app.choose_folder = lambda: chosen
    reply = json.loads(request(app, "/api/folder", b"", {"X-Token": app.token})[1])
    assert reply == {"folder": str(chosen.resolve()), "custom": True}
    upload(app)
    app.job.thread.join(timeout=30)
    assert (chosen / "My song (2)" / "vocals.wav").exists()
    reply = json.loads(request(app, "/api/folder?default=1", b"", {"X-Token": app.token})[1])
    assert reply["custom"] is False


def test_the_page_knows_the_device(app):
    app.device = "cpu"
    assert b'const DEVICE = "cpu"' in request(app, "/")[1]


@pytest.mark.parametrize("m1_speed,left", [(True, 3.0), (False, None)])
def test_no_time_left_is_guessed_without_a_gpu(tmp_path, m1_speed, left):
    job = server.Job(tmp_path / "a.wav", tmp_path, "best", False,
                     lambda *args: [sys.executable, "-c", ""], m1_speed)
    job.thread.join(timeout=30)
    job._progress(["@total", "4.0", "1.0"])
    job._progress(["@done", "1.0"])
    assert job._estimate() == (0.25, left)
