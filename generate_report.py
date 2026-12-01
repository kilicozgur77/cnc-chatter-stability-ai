"""Generate benchmark metrics and publication-grade Stability Lobe & FFT figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src.chatter_classifier import ChatterDetectionSuite
from src.signal_simulator import (
    compute_fft,
    generate_milling_dataset,
    simulate_milling_signal,
)
from src.stability_physics import (
    MillingDynamicsConfig,
    compute_stability_lobes,
    critical_depth_at_rpm,
    suggest_optimal_rpm,
)

ASSETS_DIR = Path(__file__).parent / "assets"


def _plot_stability_lobes(
    config: MillingDynamicsConfig,
    test_df,
    y_test: np.ndarray,
    svm_pred: np.ndarray,
    out_path: Path,
) -> None:
    """Plot analytical Stability Lobe Diagram overlaid with test predictions & pocket suggestion."""
    rpm_grid, env_depth, lobes = compute_stability_lobes(
        config, num_lobes=8, rpm_min=3500.0, rpm_max=15500.0, n_rpm_grid=450
    )

    fig, ax = plt.subplots(figsize=(12.2, 6.2), dpi=160)

    # Shaded stability regions
    ax.fill_between(rpm_grid, 0.0, env_depth, color="#dcfce7", alpha=0.65, label="Physically Stable Zone (Chatter-Free)")
    ax.fill_between(rpm_grid, env_depth, 8.0, color="#fee2e2", alpha=0.55, label="Regenerative Chatter Zone")

    for rpm_k, depth_k in lobes:
        ax.plot(rpm_k, depth_k, color="#94a3b8", linewidth=0.7, alpha=0.55)
    ax.plot(rpm_grid, env_depth, color="#0f172a", linewidth=2.2, label="Analytical Stability Boundary $b_{lim}$(RPM)")

    # Plot ML test operating points
    stable_mask = svm_pred == 0
    chatter_mask = svm_pred == 1
    ax.scatter(
        test_df.loc[stable_mask, "rpm"],
        test_df.loc[stable_mask, "depth_mm"],
        c="#16a34a",
        edgecolors="#052e16",
        s=42,
        alpha=0.85,
        label="AI Classified: Stable Cut",
        zorder=4,
    )
    ax.scatter(
        test_df.loc[chatter_mask, "rpm"],
        test_df.loc[chatter_mask, "depth_mm"],
        c="#dc2626",
        marker="^",
        edgecolors="#450a0a",
        s=52,
        alpha=0.88,
        label="AI Classified: Chatter",
        zorder=4,
    )

    # Annotate example RPM pocket optimization (bad RPM -> optimal high-speed sweet spot)
    bad_rpm, target_depth = 9200.0, 2.2
    rec_rpm, _ = suggest_optimal_rpm(target_depth, bad_rpm, rpm_grid, env_depth, safety_factor=0.72)
    ax.scatter([bad_rpm], [target_depth], color="#ea580c", s=130, marker="X", zorder=6, label="Unstable Setup Point")
    ax.scatter([rec_rpm], [target_depth], color="#2563eb", s=140, marker="*", zorder=6, label="AI Sweet-Spot RPM Recommendation")
    ax.annotate(
        "",
        xy=(rec_rpm, target_depth),
        xytext=(bad_rpm, target_depth),
        arrowprops=dict(arrowstyle="->", color="#1d4ed8", lw=2.0),
        zorder=5,
    )

    ax.set_xlim(3500, 15500)
    ax.set_ylim(0.0, 7.6)
    ax.set_xlabel("Spindle Speed (RPM)", fontsize=10.5)
    ax.set_ylabel("Axial Depth of Cut $a_p$ (mm)", fontsize=10.5)
    ax.set_title(
        "CNC Milling Stability Lobe Diagram (SLD) with Hybrid Physics + SVM Chatter Detection",
        fontsize=12.5,
        fontweight="bold",
    )
    ax.legend(loc="upper left", ncol=2, fontsize=8.3, framealpha=0.94)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_fft_comparison(config: MillingDynamicsConfig, out_path: Path) -> None:
    """Compare FFT spectra of stable tooth-passing vs. regenerative chatter."""
    rpm_grid, env_depth, _ = compute_stability_lobes(config)
    rpm = 9200.0
    b_lim = critical_depth_at_rpm(rpm, rpm_grid, env_depth)
    f_tpf = config.tooth_passing_freq_hz(rpm)

    stable_rpm = 13200.0
    _, sig_stable, _ = simulate_milling_signal(
        config, rpm=stable_rpm, depth_mm=1.8, b_lim_mm=critical_depth_at_rpm(stable_rpm, rpm_grid, env_depth), rng=np.random.default_rng(1)
    )
    _, sig_chatter, _ = simulate_milling_signal(
        config, rpm=rpm, depth_mm=b_lim * 1.45, b_lim_mm=b_lim, rng=np.random.default_rng(2)
    )

    f_s, a_s = compute_fft(sig_stable, config.sample_rate_hz)
    f_c, a_c = compute_fft(sig_chatter, config.sample_rate_hz)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True, dpi=160)
    mask = f_s <= 1400.0

    f_tpf_s = config.tooth_passing_freq_hz(stable_rpm)
    ax1.plot(f_s[mask], a_s[mask], color="#15803d", linewidth=1.3)
    ax1.axvline(f_tpf_s, color="#2563eb", linestyle="--", label=f"1x TPF ({f_tpf_s:.0f} Hz)")
    ax1.axvline(config.natural_freq_hz, color="#64748b", linestyle=":", label=f"Structural Mode fn ({config.natural_freq_hz:.0f} Hz)")
    ax1.set_title("Stable Cut (13,200 RPM, ap=1.8 mm) — Synchronous TPF Only", fontweight="bold")
    ax1.set_xlabel("Frequency (Hz)")
    ax1.set_ylabel("Acceleration Amplitude (g)")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(alpha=0.25)

    ax2.plot(f_c[mask], a_c[mask], color="#dc2626", linewidth=1.3)
    ax2.axvline(f_tpf, color="#2563eb", linestyle="--", label=f"1x TPF ({f_tpf:.0f} Hz)")
    ax2.axvline(config.natural_freq_hz, color="#ea580c", linestyle="--", linewidth=1.4, label=f"Self-Excited Chatter near fn (~{config.natural_freq_hz:.0f} Hz)")
    ax2.set_title(f"Regenerative Chatter ({rpm:.0f} RPM, ap={b_lim*1.45:.1f} mm)", fontweight="bold")
    ax2.set_xlabel("Frequency (Hz)")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(alpha=0.25)

    fig.suptitle("FFT Acoustic/Vibration Signature: Tooth-Passing Harmonics vs. Chatter Instability", fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main() -> None:
    """Train classifiers on stratified dataset, evaluate on test split, and export visuals."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    config = MillingDynamicsConfig()
    df, labels = generate_milling_dataset(config, n_samples=400, seed=42)

    x_train, x_test, y_train, y_test = train_test_split(
        df, labels, test_size=0.30, stratify=labels, random_state=42
    )

    suite = ChatterDetectionSuite(random_state=42).fit(x_train, y_train)
    svm_prob, rf_prob = suite.predict_proba_chatter(x_test)
    svm_pred = (svm_prob >= 0.5).astype(int)
    rf_pred = (rf_prob >= 0.5).astype(int)

    rpm_grid, env_depth, _ = compute_stability_lobes(config)
    rec_rpm, rec_blim = suggest_optimal_rpm(2.2, 9200.0, rpm_grid, env_depth, safety_factor=0.72)

    metrics = {
        "dataset_total_samples": int(len(df)),
        "test_samples": int(len(x_test)),
        "chatter_prevalence": round(float(np.mean(labels)), 4),
        "svm_accuracy": round(float(accuracy_score(y_test, svm_pred)), 4),
        "svm_f1": round(float(f1_score(y_test, svm_pred)), 4),
        "svm_roc_auc": round(float(roc_auc_score(y_test, svm_prob)), 4),
        "rf_accuracy": round(float(accuracy_score(y_test, rf_pred)), 4),
        "rf_f1": round(float(f1_score(y_test, rf_pred)), 4),
        "rf_roc_auc": round(float(roc_auc_score(y_test, rf_prob)), 4),
        "min_critical_depth_mm": round(float(np.min(env_depth)), 2),
        "pocket_optimization_example": {
            "unstable_rpm": 9200,
            "target_depth_mm": 2.2,
            "recommended_rpm": round(rec_rpm, 0),
            "pocket_b_lim_mm": round(rec_blim, 2),
        },
    }

    _plot_stability_lobes(config, x_test, y_test, svm_pred, ASSETS_DIR / "01_stability_lobe_diagram.png")
    _plot_fft_comparison(config, ASSETS_DIR / "02_chatter_fft_comparison.png")

    (ASSETS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
