# Stem separator

A free, open source, non-profit tool that splits a song into its parts. It runs
locally, on your computer: no servers, no accounts and no paid services. Your songs
never leave your machine.

- **Stage 1:** vocals, drums, bass, guitar, piano and other. By default it uses
  RoFormer models ([BS-RoFormer](https://github.com/openmirlab/bs-roformer-infer) and
  [Mel-Band RoFormer](https://github.com/openmirlab/melband-roformer-infer));
  [Demucs](https://github.com/adefossez/demucs) is the faster alternative.
- **Stage 2 (optional):** the drums into kick, snare, toms, hi-hat and cymbals
  with HT-RoFormer, the drum model this project uses. Two
  [alternatives](#drum-alternatives-off-by-default) are kept, off by default.

Input as **WAV, MP3, FLAC or M4A** (AAC or ALAC). Output as WAV.

> **Before using it**, read [Models and licenses](#models-and-licenses): the code is
> free, but most model weights have no clear license, and the default drum model is
> for non-commercial use only.

## Quick start (Mac and Windows)

You do not need to install anything first, and you do not need to type any commands.

1. On the GitHub page, click **Code > Download ZIP** and unzip it.
2. Double-click **`Separate.command`** on a Mac, or **`Separate.bat`** on Windows.
3. The page opens in your browser. Drop a song on it and click **Separate**. A bar shows
   the progress and the time left.

Keep the command window open while you use the page; close it to quit.
[Using the page](#using-the-page) shows each screen.

**The first time**, your computer warns you because the file was downloaded from the
internet. Only allow it with a copy downloaded from this repository.

- Mac: try to open it, then go to **System Settings > Privacy & Security** and click
  **Open Anyway**.
- Windows: unzip the whole folder first. In the "Windows protected your PC" box, click
  **More info > Run anyway**.

**On Windows**, using an NVIDIA card has been reported to work well. It needs
a recent NVIDIA driver and should work with GeForce GTX 16 / RTX 20 or newer.
Without one it runs on the processor, where best quality is very slow: choose **Fast**.
On Windows the first installation downloads about 2.3 GB more, for every PC.

The first time also needs an internet connection and patience: about 1 GB of disk for the
program (installed inside the project folder, with [uv](https://docs.astral.sh/uv/)),
then about 2.5 GB of models when you separate your first song. After that it works
offline. A 4-minute song takes about 15 minutes on an Apple M1 at best quality.

## Using the page

The page is served by your own computer: nothing is uploaded to the internet. The
screenshots use a made-up demo song.

### 1. Choose a song

![Start screen with a song chosen and the expected time](docs/screenshots/1-choose.png)

- Drop a WAV, MP3, FLAC or M4A file on the box, or click **Choose file**.
- **Best quality** uses the RoFormer models. **Fast** uses Demucs: much quicker, lower
  quality.
- On a computer without a supported graphics card, the page says so and starts with
  **Fast** selected and the drums not split. The time estimates are only shown on a Mac
  with Apple Silicon.
- **Split the drums** also separates kick, snare, toms, hi-hat and cymbals.
- The line below says how long it should take on an Apple M1. It is missing if your
  browser cannot read the file (for example Apple Lossless in Chrome).
- **Save to another folder** opens your system's folder window. The page then shows the
  full path, with **Change** and **Use default**. The choice lasts until you close the
  program.
- Click **Separate**.

### 2. Wait

![Progress bar with the percentage and the time left](docs/screenshots/2-progress.png)

The bar shows how much is done and the time left, measured on your computer. The first
time, it also shows the download of each model. **Cancel** stops the separation.

### 3. Listen and save

![Results with one row per track and the drum pieces shown](docs/screenshots/3-results.png)

- **Play** starts all the tracks together; the bar above them moves through the song.
- On each track, **M** mutes it, **S** plays it alone (solo) and the slider sets its
  volume. These only change what you hear, not the saved files.
- **Show pieces** replaces the whole drum track with its pieces.
- **WAV** downloads that track. **Open folder** shows all of them.
- **New song**, or **← Back**, returns to the first screen. The files stay saved.

The WAV files are in `output/<song name>/` inside the project folder, or in the folder
you picked. A copy of each song you add is kept in `data/input/`. Songs with the same
name get a number, so nothing is overwritten.

### Logs

Every run, from the page or the terminal, writes a file in `logs/` inside the project
folder: the date, your system, whether it used the graphics card, the song's file name,
the mode and algorithms, how long each step took, the result (OK, FAILED or
CANCELLED) and any error. The logs stay on your computer.
Your home folder is written as `~`; check the song names before you share a log.

### Report

Each song's folder also gets a `report.txt`, next to the tracks: the result (OK, FAILED
with the reason, or CANCELLED), the date, the mode, the algorithms, whether it ran on the
graphics card, how long it took, the tracks and the name of the log with the details.

While you listen, the tracks are held in memory: about 1 GB for a 4-minute song with the
drum pieces. The page has been tested in Chrome, not yet in Safari.

## From the terminal

This also works on Windows and Linux. You need [uv](https://docs.astral.sh/uv/); ffmpeg and git are
only needed if you want to clone the repository.

```bash
git clone https://github.com/galix85/steams-splitter.git
cd steams-splitter
uv sync
uv run separate-ui                                # the web interface
uv run separate "data/input/My song.m4a" --drums        # or the command line
```

With the command line the song can be anywhere (quote names with spaces), and the result
goes to `output/My song/`, or wherever `-o` says:

```bash
uv run separate ~/"Music/My song.m4a" --drums -o ~/Desktop/stems
```

## Usage

```bash
uv run separate song.wav -o output/
uv run separate song.mp3 -o output/ --drums
uv run separate *.flac -o output/ --model htdemucs_6s   # much faster
uv run separate song.m4a -o output/ --compare
```

| Option | Purpose |
|---|---|
| `-o`, `--output` | Output folder (default `output/`) |
| `--model` | `best` (default), `htdemucs_6s` (6 stems) or `htdemucs_ft` (4 stems) |
| `--compare` | Run every model, each in its own subfolder |
| `--drums` | Also split the drums into pieces (HT-RoFormer) |
| `--drum-method drumsep` | With `--drums`: use DrumSep instead of HT-RoFormer |
| `--drum-method dsp` | Split the drums without AI (implies `--drums`) |
| `--device` | `auto` (default), `cuda`, `mps` or `cpu` |
| `--shifts` | Demucs shifted passes: more is slightly better and slower. Ignored by `best` |

Result:

```
output/
└── song/
    ├── vocals.wav
    ├── drums.wav
    ├── bass.wav
    ├── guitar.wav
    ├── piano.wav
    ├── other.wav
    └── drums/          (with --drums)
        ├── kick.wav   snare.wav    toms.wav
        └── hihat.wav  cymbals.wav  other.wav
```

WAV files are stereo, 44.1 kHz, 32-bit floating point. No stem is normalized on its
own, so they keep their relative level. Mono inputs are duplicated to stereo and
other sample rates are converted to 44.1 kHz. If you process a song again, the files
are overwritten.

## The `best` preset

| Stem | Model |
|---|---|
| vocals | Mel-Band RoFormer, Kimberley Jensen |
| guitar | Mel-Band RoFormer, becruily |
| drums, bass, piano | BS-RoFormer SW |
| other | The mix minus the five stems above |

The six stems add up to the original. There is **no synthesizer stem**: synths stay in
`other`, because we found no open synth model good enough to use. The guitar model was
chosen from third-party reports; we have no reference tracks to measure guitar.

## Drum alternatives (off by default)

`--drums` always uses **HT-RoFormer**: it did best in our synthetic measurements and
was the one preferred when listening on a real song. The other two only run if you ask
for them, and their weights are not downloaded otherwise.

**DrumSep** (through [mdxnet-infer](https://github.com/openmirlab/mdxnet-infer)) gives
ride and crash as separate pieces:

```bash
uv run separate song.wav -o output/ --drums --drum-method drumsep
```

It writes to the same `drums/` folder as HT-RoFormer, so use another `-o` folder if you
want to keep both.

**Without AI** (called "option B" in the measurements):

```bash
uv run separate song.wav -o output/ --drum-method dsp
```

This splits the drums with signal processing only (non-negative factorization of the
spectrogram, in `src/separator/drums_dsp.py`). It downloads no drum weights,
so it avoids their licensing problems. Stage 1 still uses its own models.

| | HT-RoFormer (default) | Without AI |
|---|---|---|
| Pieces | kick, snare, toms, hi-hat, cymbals, other | kick, snare, toms, hi-hat, cymbals |
| Folder | `drums/` | `drums_dsp/` |
| 30 s of drums on an M1 | ~20 s | ~1 s |
| Quality on synthetic audio | Much better on every piece | Much faster, no weights |

The pieces made without AI add up exactly to the drum stem.

## What to expect

- The first run of `best` downloads about 1.7 GB, plus 750 MB the first time you use
  `--drums`. It is much slower than Demucs.
- The output is large: about 1 GB for a 4-minute song with `--drums`.
- The **piano** from `htdemucs_6s` comes out weak. `htdemucs_ft` has no piano or guitar
  stem (they stay inside "other").
- Between the Demucs models, `htdemucs_ft` is somewhat better than `htdemucs_6s` on
  drums and bass, and quite a bit slower.
- The **drum pieces** have only been measured on synthetic audio.

Figures and method in [docs/measurements.md](docs/measurements.md). As a reference,
on an Apple M1, `best` takes about 3 s per second of audio and the drum pieces about
0.7 s. `htdemucs_6s` is much faster: 30 s of audio in about 9 s.

## Hardware

Uses an NVIDIA GPU (CUDA) or Apple Silicon (MPS) if present; otherwise, the CPU. AMD
and Intel graphics cards are not used.

- **Windows (64-bit):** the project installs the CUDA build of PyTorch (from
  download.pytorch.org). A card too old for it falls back to the CPU. To check that an
  NVIDIA card is really used: `uv run pytest tests/test_gpu.py`. If a card runs out of
  memory, use the command line with `--device cpu`.
- **Intel Macs use the CPU**, so best quality is very slow there: choose **Fast**. The
  installation, the tests and the fast model with drum pieces have run on a GitHub
  machine; best quality has only been tried with Rosetta.

## Models and licenses

**This repository neither contains nor distributes weights.** They are downloaded to
your machine the first time, into `~/.cache/separator` (change it with
`SEPARATOR_CACHE`), and their sha256 is checked every time they are loaded.
**Downloading them does not by itself grant you any license** over them.

| Model | Authors | Download source | Status of the weights |
|---|---|---|---|
| `htdemucs_6s`, `htdemucs_ft` | Simon Rouard, Francisco Massa, Alexandre Défossez (Meta AI) | [adefossez on Hugging Face](https://huggingface.co/adefossez), at a pinned revision, ~55 MB and ~336 MB | **Not clear.** The MIT license covers the code; the author has said the weights are for research, and the Hugging Face repositories declare no license |
| BS-RoFormer SW | jarredou (edited checkpoint) | [enerjazzer mirror](https://huggingface.co/enerjazzer/BS-ROFO-SW-Fixed), ~700 MB | **Unknown.** The original repository is no longer reachable |
| Vocals Mel-Band RoFormer | Kimberley Jensen | [KimberleyJSN/melbandroformer](https://huggingface.co/KimberleyJSN/melbandroformer), ~910 MB | Declared MIT |
| Guitar Mel-Band RoFormer | becruily | [becruily/mel-band-roformer-guitar](https://huggingface.co/becruily/mel-band-roformer-guitar), ~45 MB | **No declared license** |
| HT-RoFormer drums | See the [model page](https://huggingface.co/Sucial/drumsep-ht-roformer) | [noblebarkrr mirror](https://huggingface.co/noblebarkrr/mvsepless_resources), ~750 MB | **Non-commercial only.** Its author reports legal issues and forbids commercial use |
| `drumsep-6stem` | aufr33 and jarredou | [openmirlab/mdxnet-infer release](https://github.com/openmirlab/mdxnet-infer/releases/tag/weights-drumsep-v1) | **No published license** |

About DrumSep: the authors' original hosting (`github.com/jarredou/models`) no longer
exists. What gets downloaded is a copy republished by a third party, openmirlab, which
states it checked it against two independent mirrors. The pinned sha256 guarantees the
file does not change, not that it is identical to the original. Other mirrors label it
with licenses that disagree with each other (MIT and CC BY-NC-SA 4.0), none of them
set by the authors. Do not assume you can use it commercially.

The **code** of this project is [MIT](LICENSE). Demucs and mdxnet-infer are too.

## Development

```bash
uv run pytest              # fast tests, without models
uv run pytest -m models    # with the real models (downloads weights)
```

| Path | Contents |
|---|---|
| `src/separator/cli.py` | Command line |
| `src/separator/server.py`, `ui.html` | Web interface, only on your computer |
| `Separate.command`, `Separate.bat` | Double-click launchers for Mac and Windows |
| `src/separator/audio.py` | Reading and writing |
| `src/separator/demix.py` | Stage 1 |
| `src/separator/roformer.py` | The `best` preset |
| `src/separator/drums.py` | Stage 2 |
| `src/separator/weights.py` | Download and verification |
| `src/separator/runlog.py` | One log file per run |
| `src/separator/report.py` | The report next to each song's tracks |
| `src/separator/device.py` | GPU or CPU selection |
| `scripts/` | Test audio and measurements |
