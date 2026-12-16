from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss

from fraud_ml.config import LogisticConfig, MLPConfig, XGBConfig
from fraud_ml.models import (
    CalibratedModel,
    build_dummy,
    build_logistic,
    build_mlp,
    build_xgb,
)
from tests.conftest import FEATURES, make_synthetic_frame


def test_dummy_and_logistic_fit_predict() -> None:
    df = make_synthetic_frame(n=400, seed=2)
    X, y = df[FEATURES], df["Class"].to_numpy()
    dummy = build_dummy().fit(X, y)
    p_dummy = dummy.predict_proba(X)[:, 1]
    assert np.allclose(p_dummy, y.mean(), atol=1e-6)

    logistic = build_logistic(LogisticConfig(C=1.0, max_iter=500), seed=2).fit(X, y)
    probs = logistic.predict_proba(X)[:, 1]
    assert probs.shape == (len(X),)
    assert ((probs >= 0) & (probs <= 1)).all()


def test_xgb_fit_predict() -> None:
    df = make_synthetic_frame(n=400, seed=5)
    X, y = df[FEATURES], df["Class"].to_numpy()
    cfg = XGBConfig(10, 3, 0.1, 0.8, 0.8, 1.0, 1.0, 1)
    model = build_xgb(cfg, seed=5, scale_pos_weight=3.0).fit(X, y)
    probs = model.predict_proba(X)[:, 1]
    assert probs.shape == (len(X),)
    assert ((probs >= 0) & (probs <= 1)).all()


def test_torch_mlp_fit_and_early_stopping() -> None:
    df = make_synthetic_frame(n=500, seed=9)
    X, y = df[FEATURES].to_numpy(), df["Class"].to_numpy()
    cfg = MLPConfig([8, 4], 0.1, 0.01, 0.0001, 128, 3, 2)
    model = build_mlp(cfg, seed=9, pos_weight=2.0)
    model.fit(X[:400], y[:400], X_val=X[400:], y_val=y[400:])
    probs = model.predict_proba(X[400:])[:, 1]
    assert probs.shape == (100,)
    assert ((probs >= 0) & (probs <= 1)).all()
    assert len(model.history_) <= 3
    assert model.best_epoch_ >= 1


def test_calibrated_model_none_sigmoid_isotonic() -> None:
    rng = np.random.default_rng(4)

    class Overconfident:
        def fit(self, X, y):  # noqa: ANN001, ANN201
            return self

        def predict_proba(self, X):  # noqa: ANN001, ANN201
            raw = np.asarray(X)[:, 0]
            # Stretch probabilities toward 0/1 (overconfident).
            stretched = 1.0 / (1.0 + np.exp(-6.0 * (raw - 0.5)))
            return np.column_stack([1 - stretched, stretched])

    X = np.linspace(0.02, 0.98, 1000).reshape(-1, 1)
    true_p = 1.0 / (1.0 + np.exp(-2.0 * (X[:, 0] - 0.5)))
    y = (rng.random(1000) < true_p).astype(int)
    base = Overconfident()
    raw_brier = brier_score_loss(y, base.predict_proba(X)[:, 1])
    for method in ["none", "sigmoid", "isotonic"]:
        cm = CalibratedModel(base, method).fit_calibrator(X, y)
        probs = cm.predict_proba(X)[:, 1]
        assert probs.shape == (1000,)
        assert ((probs >= 0) & (probs <= 1)).all()
        if method in {"sigmoid", "isotonic"}:
            assert brier_score_loss(y, probs) < raw_brier
