"""Fixed speech analysis and a phase-recovery baseline using only tensor math."""

import torch

FFT = 1024
HOP = 256
EMPHASIS = 0.94
BINS = FFT // 2 + 1
SCALE = 50.


def spectrum(samples):
    """Analyze one mono float waveform with zero padding at both edges."""
    x = torch.cat((samples[:1], samples[1:] - EMPHASIS * samples[:-1]))
    return torch.stft(x, FFT, HOP, window=torch.hann_window(FFT, device=x.device),
                      pad_mode="constant", return_complex=True).T


def acoustic(samples):
    return (spectrum(samples).abs() * SCALE).log1p()


def deemphasize(x):
    # Invert the single-pole filter by convolution with a decaying impulse.
    impulse = EMPHASIS ** torch.arange(512, device=x.device, dtype=x.dtype)
    size = 1 << (len(x) + len(impulse) - 2).bit_length()
    y = torch.fft.irfft(torch.fft.rfft(x, size) * torch.fft.rfft(impulse, size))
    return y[:len(x)]


def inverse(spec, length):
    window = torch.hann_window(FFT, device=spec.device)
    return deemphasize(torch.istft(spec.T.contiguous(), FFT, HOP, window=window, length=length))


def synthesize(features, iterations=40, seed=17, *, initial_phase=None):
    """Recover phase from a predicted log magnitude. No reference or cached phase."""
    if features.ndim != 2 or features.shape[1] != BINS or len(features) < 2:
        raise ValueError("expected two or more full spectral frames")
    if not torch.isfinite(features).all() or iterations < 1:
        raise ValueError("invalid acoustic prediction or iteration count")
    magnitude = features.T.contiguous().clamp(0, 10).expm1() / SCALE
    if initial_phase is None:
        generator = torch.Generator(device=features.device).manual_seed(seed)
        angles = torch.rand(magnitude.shape, device=features.device, generator=generator) * (2 * torch.pi)
    else:
        if (initial_phase.shape != features.shape or initial_phase.dtype != features.dtype
                or initial_phase.device != features.device or not torch.isfinite(initial_phase).all()):
            raise ValueError("expected matching finite phase angles")
        angles = initial_phase.T.contiguous()
    estimate = torch.polar(magnitude, angles)
    window = torch.hann_window(FFT, device=features.device)
    previous = 0.
    length = (len(features) - 1) * HOP + HOP // 2
    for _ in range(iterations):
        signal = torch.istft(estimate, FFT, HOP, window=window, length=length)
        rebuilt = torch.stft(signal, FFT, HOP, window=window, pad_mode="constant", return_complex=True)
        direction = rebuilt - 0.48 * previous
        previous = rebuilt
        estimate = magnitude * (direction / direction.abs().clamp_min(1e-8))
    return inverse(estimate.T, length)


def pcm16(x):
    """Prevent overflow when writing a listening copy. Never amplify a quiet clip."""
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite waveform")
    x = x / (x.abs().max() / .97).clamp_min(1.)
    return (x * 32767).round().to(torch.int16).cpu().numpy().astype("<i2").tobytes()
