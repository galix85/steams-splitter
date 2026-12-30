"""Local web interface: `separate-ui`, then use the page that opens in the browser.

The server only listens on 127.0.0.1. Each song is separated by the command line in a
subprocess, so it can be cancelled and it frees its memory when it ends.
"""

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit

import soundfile

from . import audio, device, report, runlog

PAGE = Path(__file__).with_name("ui.html")
MODELS = {"best": "best", "fast": "htdemucs_6s"}
ORDER = ("vocals", "drums", "bass", "guitar", "piano", "other")
PIECES = ("kick", "snare", "toms", "hihat", "cymbals", "other")
MAX_UPLOAD = 1024**3
# the same gain for every preview keeps their relative level and avoids clipping
PREVIEW_GAIN = 0.89


def command(song: Path, output: Path, model: str, drums: bool) -> list[str]:
    extra = ["--drums"] if drums else []
    return [sys.executable, "-m", "separator.cli", "-o", str(output), "--model", model,
            *extra, "--", str(song)]


def open_folder(folder: Path) -> None:
    """Show a folder in the file manager."""
    if sys.platform == "win32":
        os.startfile(folder.resolve())
    else:
        opener = "open" if sys.platform == "darwin" else "xdg-open"
        if shutil.which(opener):
            subprocess.run([opener, str(folder)], check=False)


def free_path(folder: Path, name: str, output: Path) -> Path:
    """A path for an upload that never replaces an earlier song or its results."""
    stem, suffix = Path(name).stem, Path(name).suffix
    taken = {p.stem for p in folder.iterdir()}
    if output.is_dir():
        taken |= {p.name for p in output.iterdir()}
    candidate, number = stem, 2
    while candidate in taken:
        candidate, number = f"{stem} ({number})", number + 1
    return folder / f"{candidate}{suffix}"


def choose_folder() -> Path | None:
    """Ask for a folder with the system's own window. None if the user closes it."""
    if sys.platform == "darwin":
        ask = ["osascript", "-e", "activate",
               "-e", 'POSIX path of (choose folder with prompt "Save the tracks in")']
    elif sys.platform == "win32":
        ask = ["powershell", "-NoProfile", "-STA", "-Command",
               "[Console]::OutputEncoding = [Text.Encoding]::UTF8;"
               "Add-Type -AssemblyName System.Windows.Forms;"
               "$d = New-Object System.Windows.Forms.FolderBrowserDialog;"
               "$o = New-Object System.Windows.Forms.Form -Property @{TopMost = $true};"
               "if ($d.ShowDialog($o) -eq 'OK') { $d.SelectedPath }"]
    elif shutil.which("zenity"):
        ask = ["zenity", "--file-selection", "--directory"]
    else:
        raise OSError("No folder window here. Use: separate-ui --output <folder>")
    reply = subprocess.run(ask, capture_output=True, encoding="utf-8", check=False)
    chosen = reply.stdout.strip()
    return Path(chosen) if chosen else None


class Job:
    def __init__(self, song: Path, output: Path, model: str, drums: bool, build=command,
                 m1_speed=True):
        # whether an Apple M1 is a fair guess of the speed before it has been measured
        self.m1_speed = m1_speed
        self.song, self.model, self.drums = song, model, drums
        self.target = output / song.stem
        self.seconds = None
        self.stage, self.error = "stems", None
        self.tracks: list[dict] = []
        self.started, self.finished = time.time(), None
        self.cancelled = False
        self.total = self.done = 0.0
        self.first = self.last = None  # (time, work done) at the first and latest chunk
        self.download = None
        self.log: deque[str] = deque(maxlen=15)
        self.log_file = runlog.new_path()  # the command line writes it; we add how it ended
        self.process = subprocess.Popen(
            build(song, output, model, drums), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace",
            env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1",
                 "SEPARATOR_PROGRESS": "1",
                 "SEPARATOR_LOG": str(self.log_file)})
        self.thread = threading.Thread(target=self._follow, daemon=True)
        self.thread.start()

    @property
    def running(self) -> bool:
        return self.stage in ("stems", "drums", "previews")

    def _follow(self) -> None:
        for line in self.process.stdout:
            if line.startswith("@"):
                self._progress(line.split())
                continue
            self.log.append(line.rstrip())
            if self.drums and "s of audio in" in line:
                self.stage = "drums"
        code = self.process.wait()
        try:
            if self.cancelled:
                self.stage = "cancelled"
            elif code:
                self.stage, self.error = "failed", "\n".join(self.log)
            else:
                self.stage = "previews"
                self.tracks = self._previews()
                self.stage = "done"
        except Exception as error:  # the page must always learn how the job ended
            self.stage, self.error = "failed", str(error)
        self.finished = time.time()
        word = {"done": "OK", "failed": "FAILED", "cancelled": "CANCELLED"}[self.stage]
        ended = f"result from the page: {word} (exit code {code}) after {self.finished - self.started:.1f} s"
        # a cancelled or crashed command line could not write its report
        if self.stage == "cancelled" or (code and not (self.target / report.NAME).exists()):
            report.write(self.target, self.song.name, word, self.model,
                         "htroformer" if self.drums else None, self.log_file)
        # a crash can end the command line before it writes what happened
        runlog.write(self.log_file, f"{ended}\n{self.error}" if self.error else ended)

    def _progress(self, words: list[str]) -> None:
        if words[0] == "@total":
            self.total, self.seconds = float(words[1]), float(words[2])
        elif words[0] == "@done":
            self.done, self.download = float(words[1]), None
            self.last = (time.time(), self.done)
            self.first = self.first or self.last
        elif words[0] == "@download":
            self.download = int(words[2])

    def _estimate(self) -> tuple[float | None, float | None]:
        """Fraction done and seconds left, at the speed seen so far on this computer."""
        if not self.total or not self.first:
            return None, None
        fraction = min(self.done / self.total, 1.0)
        speed = 1.0 if self.m1_speed else None  # work per second: 1 is an Apple M1
        # measured between chunks, so a slow chunk does not inflate the time left meanwhile
        (since, done), (until, latest) = self.first, self.last
        if latest > done and until > since:
            speed = (latest - done) / (until - since)
        return fraction, max(self.total - self.done, 0) / speed if speed else None

    def _previews(self) -> list[dict]:
        """Write 16-bit FLAC copies, light enough for the browser to play together."""
        wanted = [(n, self.target / f"{n}.wav", False) for n in ORDER]
        if self.drums:
            wanted += [(n, self.target / "drums" / f"{n}.wav", True) for n in PIECES]
        tracks = []
        for name, path, piece in wanted:
            if not path.exists():
                continue
            key = f"drums-{name}" if piece else name
            data, rate = soundfile.read(path, dtype="float32")
            preview = self.target / ".preview" / f"{key}.flac"
            preview.parent.mkdir(exist_ok=True)
            soundfile.write(preview, data * PREVIEW_GAIN, rate, subtype="PCM_16")
            self.seconds = len(data) / rate
            tracks.append({"key": key, "name": name, "piece": piece, "wav": path,
                           "preview": preview})
        return tracks

    def cancel(self) -> None:
        if self.running:
            self.cancelled = True
            self.process.terminate()

    def status(self) -> dict:
        fraction, left = self._estimate()
        return {
            "fraction": fraction, "left": left, "expected": self.total or None,
            "seconds": self.seconds, "download": self.download,
            "stage": self.stage, "error": self.error, "song": self.song.name,
            "drums": self.drums, "folder": str(self.target.resolve()),
            "elapsed": (self.finished or time.time()) - self.started,
            "tracks": [{k: t[k] for k in ("key", "name", "piece")} for t in self.tracks],
        }


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # on Windows this would let two programs share the port
    allow_reuse_address = os.name != "nt"

    def __init__(self, port: int, data: Path, output: Path, build=command):
        super().__init__(("127.0.0.1", port), Handler)
        self.data, self.output, self.build = data, output, build
        self.default_output = output
        self.choose_folder = choose_folder
        self.token = secrets.token_urlsafe(24)
        self.device = device.choose()  # the page suggests other options without a GPU
        self.job: Job | None = None
        self.lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep the terminal quiet
        pass

    def _local(self) -> bool:
        """Reject other host names, so no web site can reach this server through DNS."""
        port = self.server.server_address[1]
        return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _send(self, code: int, body: bytes, content_type: str, headers=()) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for header in headers:
            self.send_header(*header)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value, code: int = 200) -> None:
        self._send(code, json.dumps(value).encode(), "application/json")

    def _file(self, path: Path, content_type: str, download: str | None = None) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("Cache-Control", "no-store")
        if download:
            self.send_header("Content-Disposition",
                             f"attachment; filename*=UTF-8''{quote(download)}")
        self.end_headers()
        with path.open("rb") as file:
            shutil.copyfileobj(file, self.wfile)

    def do_GET(self):
        if not self._local():
            return self._json({"error": "forbidden"}, 403)
        path = unquote(urlsplit(self.path).path)
        job = self.server.job
        if path == "/":
            page = PAGE.read_text(encoding="utf-8").replace("__TOKEN__", self.server.token)
            page = page.replace("__DEVICE__", self.server.device)
            return self._send(200, page.encode(), "text/html; charset=utf-8")
        if path == "/api/job":
            return self._json(job.status() if job else {"stage": "idle"})
        if path == "/api/folder":
            return self._folder_reply()
        # files are looked up by key: no path ever comes from the request
        kind, _, key = path.strip("/").partition("/")
        track = next((t for t in job.tracks if t["key"] == key), None) if job else None
        if track and kind == "preview":
            return self._file(track["preview"], "audio/flac")
        if track and kind == "wav":
            return self._file(track["wav"], "audio/wav",
                              f"{job.song.stem} - {track['key']}.wav")
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        # a custom header cannot be sent by another web site without our permission
        if not self._local() or self.headers.get("X-Token") != self.server.token:
            return self._json({"error": "Reload the page and try again."}, 403)
        url = urlsplit(self.path)
        job = self.server.job
        if url.path == "/api/cancel":
            if job:
                job.cancel()
            return self._json({})
        if url.path == "/api/open":
            if job and job.target.is_dir():
                open_folder(job.target)
            return self._json({})
        if url.path == "/api/folder":
            return self._change_folder(parse_qs(url.query))
        if url.path == "/api/job":
            return self._start(parse_qs(url.query))
        self._json({"error": "not found"}, 404)

    def _folder_reply(self) -> None:
        self._json({"folder": str(self.server.output.resolve()),
                    "custom": self.server.output != self.server.default_output})

    def _change_folder(self, query) -> None:
        # the path never comes from the page: the user picks it in a system window
        if query.get("default"):
            self.server.output = self.server.default_output
        else:
            try:
                chosen = self.server.choose_folder()
            except OSError as error:
                return self._json({"error": str(error)}, 500)
            if chosen:
                self.server.output = chosen
        self._folder_reply()

    def _start(self, query) -> None:
        name = Path(query.get("name", [""])[0]).name
        quality = query.get("quality", ["best"])[0]
        length = int(self.headers.get("Content-Length") or 0)
        if Path(name).suffix.lower() not in audio.EXTENSIONS or name.startswith("."):
            return self._json({"error": "Use a WAV, MP3, FLAC or M4A file."}, 400)
        if quality not in MODELS or not 0 < length <= MAX_UPLOAD:
            return self._json({"error": "The request is not valid."}, 400)
        with self.server.lock:
            if self.server.job and self.server.job.running:
                return self._json({"error": "A song is already being separated."}, 409)
            self.server.data.mkdir(parents=True, exist_ok=True)
            song = free_path(self.server.data, name, self.server.output)
            with song.open("xb") as file:
                left = length
                while left:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    file.write(chunk)
                    left -= len(chunk)
            if left:
                song.unlink()
                return self._json({"error": "The upload was interrupted."}, 400)
            self.server.job = Job(song, self.server.output, MODELS[quality],
                                  query.get("drums", ["0"])[0] == "1", self.server.build,
                                  self.server.device == "mps")
        self._json(self.server.job.status())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="separate-ui", description="Web interface.")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("output"),
                        help="default folder for the results (default: output/)")
    args = parser.parse_args(argv)
    try:
        server = Server(args.port, Path("data/input"), args.output)
    except OSError:
        server = Server(0, Path("data/input"), args.output)  # port taken: any free one
    address = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Stem separator is running at {address}\nKeep this window open. "
          "Press Ctrl+C to quit.")
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if server.job:
            server.job.cancel()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
