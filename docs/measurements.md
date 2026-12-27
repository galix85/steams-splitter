# Measurements

Machine: Apple M1, 16 GB, macOS. Python 3.11, PyTorch 2.16. CUDA, Linux and Windows
have not been tested.

## Processing time (30 s of audio)

| Step | GPU (MPS) | CPU |
|---|---|---|
| Stage 1, `htdemucs_6s` | 6–9 s | 10–11 s |
| Stage 1, `htdemucs_ft` | 21 s | 42 s |
| Stage 2, drums | 22 s | 100 s |

Weight download and model loading are not included. GPU and CPU give the same result
in stage 1 (peak difference on the order of 1e-6).

## Stage 1: quality and bleed on real music

50 excerpts of 7 s from MUSDB18 (340 s), median per track. Higher is better in both
columns. SDR: similarity to the original. SIR: little bleed from other tracks.

| Track | SDR 6s | SIR 6s | SDR ft | SIR ft |
|---|---|---|---|---|
| drums | 9.4 | 21.3 | 9.9 | 22.7 |
| bass | 8.2 | 20.9 | 9.3 | 21.5 |
| other | 4.8 | 13.0 | 5.3 | 13.0 |
| vocals | 8.6 | 18.3 | 8.5 | 18.8 |

- `htdemucs_ft` is somewhat better on drums, bass and other, the same on vocals, and
  about 3–4 times slower.
- MUSDB18 has no guitar or piano tracks: for `htdemucs_6s` they are added to "other"
  for the comparison. **Piano and guitar quality has not been measured.**
- SIR is our own approximation (see `scripts/measure.py`), not comparable with figures
  published using museval.

## Stage 1: the `best` preset

Same 50 MUSDB18 excerpts. Guitar and piano are added into "other". The `htdemucs_ft`
columns repeat the table above.

| Track | SDR best | SIR best | SDR ft | SIR ft |
|---|---|---|---|---|
| drums | 12.0 | 25.6 | 9.9 | 22.7 |
| bass | 9.4 | 22.9 | 9.3 | 21.5 |
| other | 7.7 | 17.3 | 5.3 | 13.0 |
| vocals | 11.6 | 24.6 | 8.5 | 18.8 |

- We do not know whether any of these community models saw the MUSDB18 test songs
  during training. If so, these figures flatter them.
- Guitar and piano quality has not been measured.
- A 244 s song took about 13 minutes on the M1 (MPS), without the drum pieces.

## Stage 2: drums

The only measurement is on the **synthetic** drums from `scripts/synthetic_audio.py`,
because we have no real recordings with separate pieces.

| Piece | SDR stage 2 alone | SIR stage 2 alone | SDR stages 1+2 | SIR stages 1+2 |
|---|---|---|---|---|
| kick | 38.7 | 48.9 | 14.6 | 48.6 |
| snare | 2.0 | 17.2 | 2.8 | 19.3 |
| toms | -1.8 | -1.0 | -0.6 | 0.4 |
| hi-hat | 1.2 | 1.0 | 1.1 | 0.7 |
| ride | -0.2 | -15.6 | -0.1 | -16.1 |
| crash | -4.1 | -36.0 | -4.2 | -37.2 |

- The kick separates well; the snare has little bleed, but loses part of its sound,
  which ends up in the toms.
- The synthetic ride ends up almost entirely in `crash`, and crash and hi-hat mix.
  The synthetic cymbals are filtered noise, so **this does not tell how it behaves
  with real cymbals**. It still needs measuring or, at least, listening to.

## Drums: DrumSep versus option B

Same synthetic audio. For the comparison, DrumSep's `ride` and `crash` are added into
"cymbals", because option B does not tell them apart.

| Piece (stage 2 alone) | SDR DrumSep | SIR DrumSep | SDR option B | SIR option B |
|---|---|---|---|---|
| kick | 38.7 | 48.9 | 6.4 | 33.1 |
| snare | 2.0 | 17.3 | 4.0 | 9.2 |
| toms | -1.8 | -1.0 | -5.0 | -1.6 |
| hi-hat | 1.2 | 5.2 | 10.6 | 33.4 |
| cymbals | 6.0 | 20.3 | 1.6 | 19.5 |

| Piece (stages 1+2) | SDR DrumSep | SIR DrumSep | SDR option B | SIR option B |
|---|---|---|---|---|
| kick | 14.6 | 48.6 | 5.8 | 36.3 |
| snare | 2.8 | 19.3 | 2.9 | 7.2 |
| toms | -0.6 | 0.4 | -4.6 | -1.7 |
| hi-hat | 1.1 | 4.9 | 7.3 | 29.3 |
| cymbals | 5.9 | 26.4 | 1.6 | 19.5 |

- Added up as "cymbals", DrumSep separates cymbals well: the problem in the previous
  table is mostly that it confuses ride with crash.
- Option B's bands were chosen by hand and this synthetic audio is simple, so it will
  probably do worse on real recordings.
- Time for 30 s: DrumSep ~21 s (MPS), option B ~1 s (CPU).

## Drums: three AI models

Same synthetic drums, stage 1 done with `best`. `ride` and `crash` of the 6-stem
DrumSep are added into "cymbals". 5stem is jarredou's 5-piece DrumSep, which was not
adopted. HT-RoFormer is now the default. Synthetic audio only: listen before trusting it.

**Synthetic drums, stage 2 alone (dB)**

| Track | SDR 6stem (current) | SIR 6stem (current) | SDR 5stem | SIR 5stem | SDR htroformer | SIR htroformer |
|---|---|---|---|---|---|---|
| hihat | 1.2 | 5.2 | -0.6 | -0.7 | 9.4 | 32.5 |
| kick | 38.7 | 48.9 | 32.7 | 52.5 | 37.4 | 68.1 |
| snare | 2.0 | 17.3 | 1.1 | 9.9 | 19.0 | 32.7 |
| toms | -1.8 | -1.0 | -2.6 | -2.4 | 19.3 | 29.4 |
| cymbals | 6.0 | 20.3 | 0.7 | 18.6 | 11.5 | 30.9 |

**Synthetic drums, stages 1+2 (dB)**

| Track | SDR 6stem (current) | SIR 6stem (current) | SDR 5stem | SIR 5stem | SDR htroformer | SIR htroformer |
|---|---|---|---|---|---|---|
| hihat | 1.8 | 7.2 | -0.5 | -0.3 | 9.7 | 31.4 |
| kick | 16.8 | 49.1 | 16.7 | 60.0 | 16.9 | 55.0 |
| snare | 1.9 | 16.9 | 1.2 | 10.8 | 20.2 | 33.0 |
| toms | -1.8 | -1.2 | -2.4 | -2.2 | 22.8 | 38.3 |
| cymbals | 5.2 | 20.9 | 0.3 | 16.9 | 8.4 | 33.4 |

## How to reproduce

```bash
uv run python scripts/measure.py
uv run --with imageio-ffmpeg python scripts/measure.py --musdb folder/MUSDB18-7/test
```

The MUSDB18 samples are downloaded from <https://zenodo.org/records/3270814>. They are
for research use and are not included in this repository.
