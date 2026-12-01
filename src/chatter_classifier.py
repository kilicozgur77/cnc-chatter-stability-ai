"""ML chatter classifiers (RBF-SVM and Random Forest) with stability pocket advisor."""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


FEATURE_COLUMNS = [
    "rms_g",
    "kurtosis",
    "tpf_amp",
    "chatter_peak_amp",
    "chatter_band_rms",
    "non_sync_energy_ratio",
    "chatter_to_tpf_ratio",
    "spectral_entropy",
]


class ChatterDetectionSuite:
    """Trains and compares RBF-SVM and Random Forest chatter detectors."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.svm_pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("svm", SVC(kernel="rbf", C=2.0, probability=True, random_state=random_state)),
            ]
        )
        self.rf_model = RandomForestClassifier(
            n_estimators=180,
            max_depth=8,
            random_state=random_state,
        )

    def fit(self, features: pd.DataFrame, labels) -> "ChatterDetectionSuite":
        """Fit both classifiers on spectral & time-domain features (no physics label leak)."""
        x = features[FEATURE_COLUMNS]
        self.svm_pipeline.fit(x, labels)
        self.rf_model.fit(x, labels)
        return self

    def predict_proba_chatter(self, features: pd.DataFrame) -> tuple:
        """Return chatter probability arrays from (SVM, Random Forest)."""
        x = features[FEATURE_COLUMNS]
        svm_prob = self.svm_pipeline.predict_proba(x)[:, 1]
        rf_prob = self.rf_model.predict_proba(x)[:, 1]
        return svm_prob, rf_prob
