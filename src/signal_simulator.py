"""CNC milling vibration simulator and chatter spectral feature extraction."""

import numpy as np
import pandas as pd
from scipy.stats import kurtosis

from src.stability_physics import (
    MillingDynamicsConfig,
    compute_stability_lobes,
    critical_depth_at_rpm,
)


def compute_fft(signal: np.ndarray, sample_rate_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute single-sided Hann-windowed FFT amplitude spectrum."""
    n = len(signal)
    window = np.hanning(n)
    windowed = (signal - np.mean(signal)) * window
    amps = (2.0 / np.sum(window)) * np.abs(np.fft.rfft(windowed))
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate_hz)
    return freqs, amps


def simulate_milling_signal(
    config: MillingDynamicsConfig,
    rpm: float,
    depth_mm: float,
    b_lim_mm: float,
    noise_std: float = 0.09,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Simulate milling accelerometer signal and return (t, signal, is_chatter)."""
    if rng is None:
        rng = np.random.default_rng(42)

    n_samples = int(config.sample_rate_hz * config.window_duration_s)
    t = np.arange(n_samples) / config.sample_rate_hz
    f_tpf = config.tooth_passing_freq_hz(rpm)

    # Forced vibration at tooth-passing frequency and harmonics (scales modestly with depth)
    forced_scale = 0.25 + 0.05 * depth_mm
    signal = forced_scale * (
        0.75 * np.sin(2.0 * np.pi * f_tpf * t)
        + 0.35 * np.sin(2.0 * np.pi * (2.0 * f_tpf) * t + 0.5)
        + 0.18 * np.sin(2.0 * np.pi * (3.0 * f_tpf) * t + 1.1)
    )

    margin_ratio = depth_mm / max(b_lim_mm, 0.1)
    is_chatter = 1 if margin_ratio >= 0.98 else 0

    if margin_ratio >= 0.88:
        # Self-excited chatter near natural frequency f_n (non-synchronous with TPF)
        chatter_growth = np.clip((margin_ratio - 0.88) / 0.45, 0.05, 1.5)
        f_c = config.natural_freq_hz * (1.035 + float(rng.uniform(-0.015, 0.025)))
        chatter_amp = 1.15 * chatter_growth
        signal = signal + chatter_amp * (
            np.sin(2.0 * np.pi * f_c * t)
            + 0.35 * np.sin(2.0 * np.pi * abs(f_c - f_tpf) * t + 0.3)
            + 0.30 * np.sin(2.0 * np.pi * (f_c + f_tpf) * t + 0.8)
        )

    signal = signal + rng.normal(0.0, noise_std, size=n_samples)
    return t, signal, is_chatter


def extract_chatter_features(
    signal: np.ndarray,
    rpm: float,
    depth_mm: float,
    config: MillingDynamicsConfig,
) -> dict[str, float]:
    """Extract physics-informed time & frequency indicators distinguishing chatter from TPF."""
    freqs, amps = compute_fft(signal, config.sample_rate_hz)
    f_tpf = config.tooth_passing_freq_hz(rpm)

    rms = float(np.sqrt(np.mean(signal ** 2)))
    kurt = float(kurtosis(signal, fisher=False))

    # Mask out synchronous tooth-passing harmonics (+/- 14 Hz) to isolate non-synchronous chatter
    sync_mask = np.zeros_like(freqs, dtype=bool)
    for mult in (1, 2, 3, 4):
        harmonic = mult * f_tpf
        sync_mask |= np.abs(freqs - harmonic) <= 14.0

    tpf_band = (np.abs(freqs - f_tpf) <= 12.0)
    tpf_amp = float(np.max(amps[tpf_band])) if np.any(tpf_band) else 0.0

    # Resonance / chatter region around natural frequency excluding synchronous harmonics
    res_band = (
        (freqs >= config.natural_freq_hz * 0.78)
        & (freqs <= config.natural_freq_hz * 1.38)
        & (~sync_mask)
    )
    chatter_peak_amp = float(np.max(amps[res_band])) if np.any(res_band) else 0.0
    chatter_band_rms = float(np.sqrt(np.mean(amps[res_band] ** 2))) if np.any(res_band) else 0.0

    non_sync_mask = (~sync_mask) & (freqs >= 80.0)
    non_sync_energy = float(np.sum(amps[non_sync_mask] ** 2))
    total_energy = float(np.sum(amps[freqs >= 40.0] ** 2)) + 1e-12
    non_sync_ratio = non_sync_energy / total_energy

    chatter_to_tpf_ratio = chatter_peak_amp / max(tpf_amp, 1e-6)

    probs = (amps[freqs >= 40.0] ** 2) / total_energy
    probs = probs[probs > 1e-12]
    spectral_entropy = float(-np.sum(probs * np.log2(probs)))

    return {
        "rpm": float(rpm),
        "depth_mm": float(depth_mm),
        "rms_g": rms,
        "kurtosis": kurt,
        "tpf_amp": tpf_amp,
        "chatter_peak_amp": chatter_peak_amp,
        "chatter_band_rms": chatter_band_rms,
        "non_sync_energy_ratio": non_sync_ratio,
        "chatter_to_tpf_ratio": chatter_to_tpf_ratio,
        "spectral_entropy": spectral_entropy,
    }


def generate_milling_dataset(
    config: MillingDynamicsConfig,
    n_samples: int = 360,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate stratified cutting tests across the (RPM, Axial Depth) domain."""
    rng = np.random.default_rng(seed)
    rpm_grid, env_depth, _ = compute_stability_lobes(config)

    rows: list[dict[str, float]] = []
    labels: list[int] = []

    for _ in range(n_samples):
        rpm = float(rng.uniform(3500.0, 15500.0))
        depth_mm = float(rng.uniform(0.4, 7.5))
        b_lim = critical_depth_at_rpm(rpm, rpm_grid, env_depth)
        _, sig, label = simulate_milling_signal(
            config=config,
            rpm=rpm,
            depth_mm=depth_mm,
            b_lim_mm=b_lim,
            noise_std=0.09,
            rng=rng,
        )
        feats = extract_chatter_features(sig, rpm, depth_mm, config)
        rows.append(feats)
        labels.append(label)

    return pd.DataFrame(rows), np.array(labels, dtype=int)
