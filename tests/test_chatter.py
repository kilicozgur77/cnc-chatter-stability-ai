"""Unit tests for analytical stability lobes, FFT chatter features, and ML suite."""

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from src.chatter_classifier import ChatterDetectionSuite
from src.signal_simulator import (
    extract_chatter_features,
    generate_milling_dataset,
    simulate_milling_signal,
)
from src.stability_physics import (
    MillingDynamicsConfig,
    compute_stability_lobes,
    critical_depth_at_rpm,
    suggest_optimal_rpm,
)


def test_stability_lobes_have_positive_pockets() -> None:
    cfg = MillingDynamicsConfig()
    rpm_grid, env_depth, lobes = compute_stability_lobes(cfg)
    assert len(lobes) == 8
    assert np.min(env_depth) > 0.4
    assert np.max(env_depth) > 2.5 * np.min(env_depth)

    rec_rpm, rec_depth = suggest_optimal_rpm(2.0, 9200.0, rpm_grid, env_depth)
    assert rec_depth >= 2.0
    assert 3500.0 <= rec_rpm <= 15500.0


def test_chatter_fft_isolates_non_synchronous_resonance() -> None:
    cfg = MillingDynamicsConfig()
    rpm = 9200.0
    rpm_grid, env_depth, _ = compute_stability_lobes(cfg)
    b_lim = critical_depth_at_rpm(rpm, rpm_grid, env_depth)

    _, sig_stable, lbl_s = simulate_milling_signal(cfg, rpm, depth_mm=0.6, b_lim_mm=b_lim, rng=np.random.default_rng(1))
    _, sig_chatter, lbl_c = simulate_milling_signal(cfg, rpm, depth_mm=b_lim * 1.6, b_lim_mm=b_lim, rng=np.random.default_rng(2))

    assert lbl_s == 0
    assert lbl_c == 1

    f_s = extract_chatter_features(sig_stable, rpm, 0.6, cfg)
    f_c = extract_chatter_features(sig_chatter, rpm, b_lim * 1.6, cfg)
    assert f_c["chatter_peak_amp"] > 3.0 * f_s["chatter_peak_amp"]


def test_classifiers_achieve_high_accuracy_on_heldout_split() -> None:
    cfg = MillingDynamicsConfig()
    df, labels = generate_milling_dataset(cfg, n_samples=250, seed=42)
    x_tr, x_te, y_tr, y_te = train_test_split(df, labels, test_size=0.3, stratify=labels, random_state=42)

    suite = ChatterDetectionSuite(random_state=42).fit(x_tr, y_tr)
    svm_prob, rf_prob = suite.predict_proba_chatter(x_te)

    assert accuracy_score(y_te, (svm_prob >= 0.5).astype(int)) >= 0.90
    assert accuracy_score(y_te, (rf_prob >= 0.5).astype(int)) >= 0.90
