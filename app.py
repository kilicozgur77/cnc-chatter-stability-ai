"""Interactive Streamlit CNC Milling Chatter & Stability Lobe Assistant."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.chatter_classifier import ChatterDetectionSuite
from src.signal_simulator import (
    compute_fft,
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

st.set_page_config(page_title="CNC Chatter Stability AI", page_icon="🛠️", layout="wide")
st.title("🛠️ CNC Milling Chatter Detection & Stability Lobe Advisor")
st.caption("Dipl.-Ing. (TU) Özgür Kılıç | Analytical Machine Dynamics (Altintas-Budak) + Hybrid ML (SVM / Random Forest)")


@st.cache_resource
def load_chatter_engine():
    cfg = MillingDynamicsConfig()
    df, labels = generate_milling_dataset(cfg, n_samples=360, seed=42)
    suite = ChatterDetectionSuite(random_state=42).fit(df, labels)
    rpm_grid, env_depth, _ = compute_stability_lobes(cfg, num_lobes=8, rpm_min=3500.0, rpm_max=15500.0)
    return cfg, suite, rpm_grid, env_depth


config, suite, rpm_grid, env_depth = load_chatter_engine()

with st.sidebar:
    st.header("CNC Cutting Parameters")
    rpm = st.slider("Spindle Speed (RPM)", min_value=3500, max_value=15500, value=9200, step=100)
    depth_mm = st.slider("Axial Depth of Cut ap (mm)", min_value=0.5, max_value=6.5, value=2.2, step=0.1)
    noise_std = st.slider("Measurement Noise (g)", min_value=0.04, max_value=0.25, value=0.09, step=0.01)

b_lim = critical_depth_at_rpm(float(rpm), rpm_grid, env_depth)
_, signal, _ = simulate_milling_signal(config, float(rpm), float(depth_mm), b_lim, noise_std=noise_std, rng=np.random.default_rng(99))
feats = extract_chatter_features(signal, float(rpm), float(depth_mm), config)
svm_prob, rf_prob = suite.predict_proba_chatter(pd.DataFrame([feats]))
chatter_risk = 0.5 * (float(svm_prob[0]) + float(rf_prob[0]))
rec_rpm, rec_blim = suggest_optimal_rpm(float(depth_mm), float(rpm), rpm_grid, env_depth, safety_factor=0.85)

c1, c2, c3, c4 = st.columns(4)
c1.metric("AI Chatter Risk", f"{chatter_risk * 100:.1f}%")
c2.metric("Critical Depth b_lim", f"{b_lim:.2f} mm")
c3.metric("Status", "⚠️ CHATTER" if chatter_risk >= 0.5 else "✅ STABLE CUT")
c4.metric("Recommended Safe RPM", f"{rec_rpm:,.0f} RPM", delta=f"b_lim: {rec_blim:.2f} mm")

col_left, col_right = st.columns(2)
with col_left:
    st.subheader("Stability Lobe Diagram (Operating Point)")
    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.fill_between(rpm_grid, 0, env_depth, color="#dcfce7", alpha=0.7)
    ax.fill_between(rpm_grid, env_depth, 7.0, color="#fee2e2", alpha=0.55)
    ax.plot(rpm_grid, env_depth, color="#0f172a", lw=2)
    ax.scatter([rpm], [depth_mm], color="#dc2626" if chatter_risk >= 0.5 else "#16a34a", s=120, zorder=5, label="Current Setup")
    ax.scatter([rec_rpm], [depth_mm], color="#2563eb", marker="*", s=150, zorder=6, label="Optimal Pocket RPM")
    ax.set_xlabel("Spindle Speed (RPM)")
    ax.set_ylabel("Axial Depth ap (mm)")
    ax.set_ylim(0, 7.0)
    ax.legend()
    ax.grid(alpha=0.25)
    st.pyplot(fig)

with col_right:
    st.subheader("Live FFT Vibration Spectrum (Hz)")
    freqs, amps = compute_fft(signal, config.sample_rate_hz)
    mask = freqs <= 1400.0
    st.line_chart(pd.DataFrame({"Amplitude (g)": amps[mask]}, index=np.round(freqs[mask], 1)))
