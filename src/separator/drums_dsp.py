"""Stage 2, option B: split the drums with signal processing, no AI and no weights.

Non-negative matrix factorization (NMF) of the spectrogram: each group of pieces
starts from a frequency band and the algorithm fits its shape and hits to the
recording. Cymbals are then separated from the hi-hat by duration: what dies
away quickly is hi-hat and what sustains is cymbal. It does not tell ride from
crash.

Each piece is a mask over the input, so the five add up to the original.
"""

import torch

PIECES = ("kick", "snare", "toms", "hihat", "cymbals")

N_FFT = 2048
HOP = 512
ITERATIONS = 100

# group: (components, minimum frequency, maximum) in Hz
_GROUPS = {
    "kick": (2, 25, 130),
    "snare": (4, 150, 9000),
    "toms": (3, 80, 450),
    "metal": (5, 3000, 20000),
}
_SUSTAIN_WINDOW = 13  # frames, about 150 ms


def _templates(frequencies: torch.Tensor, rng: torch.Generator):
    columns, groups = [], []
    for group, (components, lowest, highest) in _GROUPS.items():
        band = ((frequencies >= lowest) & (frequencies <= highest)).float()
        for _ in range(components):
            noise = 0.5 + torch.rand(len(frequencies), generator=rng)
            columns.append(band * noise + 1e-4)
            groups.append(group)
    return torch.stack(columns, 1), groups


def _factorize(v: torch.Tensor, w: torch.Tensor, rng: torch.Generator):
    """NMF with Kullback-Leibler divergence: v ≈ w @ h."""
    h = torch.rand(w.shape[1], v.shape[1], generator=rng) + 0.1
    for _ in range(ITERATIONS):
        h *= (w.T @ (v / (w @ h + 1e-9))) / (w.sum(0)[:, None] + 1e-9)
        w *= ((v / (w @ h + 1e-9)) @ h.T) / (h.sum(1)[None, :] + 1e-9)
    return w, h


def _sustained(x: torch.Tensor) -> torch.Tensor:
    """Morphological opening over time: removes the short hits in each band."""
    half = _SUSTAIN_WINDOW // 2

    def maximum(y):
        return torch.nn.functional.max_pool1d(y, _SUSTAIN_WINDOW, 1, half)

    minimum = -maximum(-x[None])
    return torch.minimum(maximum(minimum)[0], x)


def separate(wave: torch.Tensor) -> dict[str, torch.Tensor]:
    """Split the drum stem (2, samples) into pieces."""
    samples = wave.shape[1]
    window = torch.hann_window(N_FFT)
    # very short audio needs padding for the transform
    padded = torch.nn.functional.pad(wave, (0, max(0, N_FFT - samples)))
    spectrum = torch.stft(padded, N_FFT, HOP, window=window, return_complex=True)
    v = spectrum.abs().mean(0)

    rng = torch.Generator().manual_seed(0)
    frequencies = torch.linspace(0, 22_050, v.shape[0])
    w, groups = _templates(frequencies, rng)
    w, h = _factorize(v / (v.max() + 1e-9), w, rng)

    model = {}
    for group in _GROUPS:
        indices = [i for i, g in enumerate(groups) if g == group]
        model[group] = w[:, indices] @ h[indices]
    metal = model.pop("metal")
    model["cymbals"] = _sustained(metal)
    model["hihat"] = metal - model["cymbals"]

    total = sum(m**2 for m in model.values())
    pieces = {}
    for name in PIECES:
        mask = torch.where(total > 0, model[name] ** 2 / total, 1 / len(PIECES))
        audio = torch.istft(spectrum * mask, N_FFT, HOP, window=window, length=padded.shape[1])
        pieces[name] = audio[:, :samples]
    return pieces
