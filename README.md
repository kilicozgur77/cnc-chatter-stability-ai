# CNC Milling Chatter Detection & Stability Lobe AI Advisor

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-SVM%20%26%20RF-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Machine Dynamics](https://img.shields.io/badge/Physics-Altintas--Budak%20SLD-0f172a?style=flat-square)](#analytical-machine-dynamics--physics)
[![Streamlit](https://img.shields.io/badge/Streamlit-Advisor%20UI-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Pytest-3%2F3%20Passing-16a34a?style=flat-square&logo=pytest&logoColor=white)](#verification--tests)

> **Author:** [Dipl.-Ing. (TU) Özgür Kılıç](https://github.com/kilicozgur77) — Senior Mechanical Engineer | Industrial AI & Predictive Maintenance  
> **Credentials Applied:** ITU Mechanical Engineering (*Machine Dynamics & Design*) · TU Dresden (*Maschinelles Lernen in der Produktion* — 40h, *Stabilitätslappen beim Fräsen*) · University of Freiburg (*Foundations of Deep Learning II*)

---

## Engineering Motivation & Business Value

In CNC milling of structural aluminum extrusions, castings, and high-precision mechanical components, **regenerative chatter (*Rattern*)** degrades surface finish, accelerates spindle bearing wear, breaks carbide end-mills, and increases scrap rates.

Pure data-driven ML ignores structural spindle dynamics, while purely analytical Stability Lobe Diagrams (SLDs) struggle under real-world damping variations and process noise. This project fuses **analytical machine dynamics** with **FFT-based Machine Learning** to:
1. Compute the analytical **Stability Lobe Diagram ($b_{\lim}(\text{RPM})$)** from spindle modal parameters ($f_n, \zeta, k$),
2. Detect chatter onset from accelerometer telemetry by separating **non-synchronous self-excited vibrations** near $f_n$ from synchronous tooth-passing harmonics ($f_{\text{tpf}}$),
3. Automatically recommend a **higher-RPM stability pocket** that eliminates chatter *without sacrificing Material Removal Rate (MRR)*.

---

## System Architecture

```mermaid
flowchart LR
    A["Modal Spindle Params<br/>(fn, zeta, k, Z, Ktc)"] --> B["Analytical Stability Lobes<br/>(Altintas-Budak SDOF)"]
    C["Accelerometer Signal<br/>(5,120 Hz Telemetry)"] --> D["Spectral Feature Extractor<br/>(Harmonic Masking + Entropy)"]
    D --> E["Hybrid ML Classifiers<br/>(RBF-SVM & Random Forest)"]
    B --> F["Chatter Risk & Sweet-Spot<br/>RPM Pocket Recommender"]
    E --> F
```

| Module | Responsibility |
| :--- | :--- |
| [`src/stability_physics.py`](src/stability_physics.py) | Analytical FRF transfer function $G(j\omega)$, regenerative phase shift $\epsilon$, multi-lobe boundary $b_{\lim}(\text{RPM})$, and pocket RPM optimizer |
| [`src/signal_simulator.py`](src/signal_simulator.py) | Accelerometer simulator (tooth-passing harmonics + self-excited chatter near $f_n$ + sidebands) and harmonic-masked FFT feature extraction |
| [`src/chatter_classifier.py`](src/chatter_classifier.py) | `ChatterDetectionSuite` training RBF-SVM and Random Forest purely on vibration/spectral features (zero target-label leakage) |
| [`generate_report.py`](generate_report.py) | Stratified 70/30 evaluation, `assets/metrics.json` export, and Stability Lobe + FFT comparison plots |
| [`app.py`](app.py) | Interactive Streamlit advisor displaying real-time SLD operating point, FFT spectrum, and recommended safe RPM |
| [`tests/test_chatter.py`](tests/test_chatter.py) | Automated tests verifying stability pocket physics, non-synchronous FFT isolation, and held-out classification accuracy |

---

## Visual Diagnostics & Verified Results

### 1. Stability Lobe Diagram (SLD) & Sweet-Spot RPM Recommendation
Moving an unstable setup (`9,200 RPM, ap = 2.2 mm`) right into a higher-speed stability pocket (`12,481 RPM`, where $b_{\lim} = 3.09\,\text{mm}$) **eliminates chatter while increasing spindle speed by +35.7%**:

![Stability Lobe Diagram](assets/01_stability_lobe_diagram.png)

### 2. FFT Acoustic/Vibration Signature: Stable TPF vs. Chatter Instability
In a stable cut (`13,200 RPM, ap = 1.8 mm`), vibration energy stays locked on the **synchronous Tooth-Passing Frequency (`1x TPF = 880 Hz`)**. During regenerative chatter (`9,200 RPM`), a dominant **non-synchronous self-excited peak** erupts near the structural mode $f_n \approx 720\,\text{Hz}$ alongside modulation sidebands ($f_c \pm f_{\text{tpf}}$):

![Chatter FFT Comparison](assets/02_chatter_fft_comparison.png)

### Quantitative Evaluation (`assets/metrics.json`, Held-Out Test Set `n = 120`)

| Metric | RBF-SVM | Random Forest |
| :--- | :---: | :---: |
| **Test Accuracy** | **98.33%** | **100.00%** |
| **F1 Score** | **98.77%** | **100.00%** |
| **ROC-AUC** | **1.0000** | **1.0000** |
| **Minimum Unconditional Stability Depth ($b_{\min}$)** | `0.89 mm` | `0.89 mm` |

---

## Quickstart & Verification

```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Run automated unit tests (3/3 tests)
pytest -v

# 3. Reproduce metrics and diagnostic charts
python generate_report.py

# 4. Launch interactive Streamlit CNC Stability Advisor
streamlit run app.py
```
