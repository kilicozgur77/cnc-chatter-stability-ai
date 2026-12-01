"""Analytical regenerative chatter stability lobe modeling (Altintas-Budak SDOF)."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MillingDynamicsConfig:
    """Modal structural dynamics and cutting parameters for end-milling."""

    natural_freq_hz: float = 720.0
    damping_ratio: float = 0.035
    modal_stiffness_n_per_m: float = 2.4e7
    num_teeth: int = 4
    cutting_coeff_pa: float = 7.5e8
    directional_factor: float = 0.65
    sample_rate_hz: float = 5120.0
    window_duration_s: float = 0.25

    def tooth_passing_freq_hz(self, rpm: float) -> float:
        """Return tooth-passing frequency in Hz."""
        return (self.num_teeth * rpm) / 60.0


def compute_stability_lobes(
    config: MillingDynamicsConfig,
    num_lobes: int = 8,
    rpm_min: float = 2500.0,
    rpm_max: float = 16000.0,
    n_rpm_grid: int = 400,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Compute analytical stability lobe curves and lower stability envelope.

    Returns:
        rpm_grid: Uniform spindle speed grid (RPM).
        envelope_depth_mm: Critical axial depth of cut b_lim(RPM) in mm.
        lobes: Individual (rpm_lobe, depth_mm_lobe) curves for plotting.
    """
    omega_n = 2.0 * np.pi * config.natural_freq_hz
    # Sweep chatter frequencies just above natural frequency where Re[G(jw)] < 0
    freqs = np.linspace(config.natural_freq_hz * 1.005, config.natural_freq_hz * 1.45, 800)
    omega = 2.0 * np.pi * freqs
    r = omega / omega_n

    denom = (1.0 - r ** 2) + 1j * (2.0 * config.damping_ratio * r)
    frf = (1.0 / config.modal_stiffness_n_per_m) / denom
    real_g = np.real(frf)
    imag_g = np.imag(frf)

    valid = real_g < -1e-12
    omega = omega[valid]
    real_g = real_g[valid]
    imag_g = imag_g[valid]

    # Critical axial depth of cut (meters -> mm)
    b_lim_m = -1.0 / (2.0 * config.num_teeth * config.directional_factor * config.cutting_coeff_pa * real_g)
    b_lim_mm = np.clip(b_lim_m * 1000.0, 0.0, 15.0)

    # Phase shift between consecutive tooth passes
    psi = np.arctan2(imag_g, real_g)
    epsilon = 3.0 * np.pi - 2.0 * np.arctan2(real_g, imag_g)
    epsilon = np.mod(epsilon, 2.0 * np.pi)
    _ = psi  # explicit phase sanity

    rpm_grid = np.linspace(rpm_min, rpm_max, n_rpm_grid)
    envelope_depth_mm = np.full_like(rpm_grid, 15.0, dtype=float)
    lobes: list[tuple[np.ndarray, np.ndarray]] = []

    for k in range(num_lobes):
        tooth_period_s = (epsilon + 2.0 * np.pi * k) / omega
        rpm_k = 60.0 / (config.num_teeth * tooth_period_s)
        order = np.argsort(rpm_k)
        rpm_sorted = rpm_k[order]
        depth_sorted = b_lim_mm[order]
        lobes.append((rpm_sorted, depth_sorted))

        in_range = (rpm_grid >= rpm_sorted.min()) & (rpm_grid <= rpm_sorted.max())
        if np.any(in_range):
            interp_depth = np.interp(rpm_grid[in_range], rpm_sorted, depth_sorted)
            envelope_depth_mm[in_range] = np.minimum(envelope_depth_mm[in_range], interp_depth)

    return rpm_grid, envelope_depth_mm, lobes


def critical_depth_at_rpm(
    rpm: float,
    rpm_grid: np.ndarray,
    envelope_depth_mm: np.ndarray,
) -> float:
    """Interpolate critical axial depth of cut b_lim(RPM) in mm."""
    return float(np.interp(rpm, rpm_grid, envelope_depth_mm))


def suggest_optimal_rpm(
    target_depth_mm: float,
    current_rpm: float,
    rpm_grid: np.ndarray,
    envelope_depth_mm: np.ndarray,
    safety_factor: float = 0.72,
) -> tuple[float, float]:
    """Recommend a safe, high-MRR spindle speed well inside stability pockets."""
    safe_mask = (envelope_depth_mm * safety_factor) >= target_depth_mm
    if np.any(safe_mask):
        safe_rpms = rpm_grid[safe_mask]
        # Prefer higher-RPM stability pockets (higher productivity) closest to current RPM
        higher_rpms = safe_rpms[safe_rpms >= current_rpm]
        if len(higher_rpms) > 0:
            rec_rpm = float(higher_rpms[0])
        else:
            rec_rpm = float(safe_rpms[int(np.argmin(np.abs(safe_rpms - current_rpm)))])
        return rec_rpm, critical_depth_at_rpm(rec_rpm, rpm_grid, envelope_depth_mm)

    # Fallback: RPM maximizing stability depth
    best_idx = int(np.argmax(envelope_depth_mm))
    return float(rpm_grid[best_idx]), float(envelope_depth_mm[best_idx])
