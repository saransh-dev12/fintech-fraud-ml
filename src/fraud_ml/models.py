"""Models: baselines, gradient boosting, PyTorch MLP and probability calibration."""

from __future__ import annotations

import copy
import random
from typing import Any

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Import XGBoost before PyTorch: on macOS arm64, importing torch first and then
# loading XGBoost's OpenMP runtime can segfault in this environment.
try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - surfaced when the model is built
    XGBClassifier = None  # type: ignore[assignment,misc]

import torch  # noqa: E402
from torch import nn  # noqa: E402

# Single-threaded Torch avoids an OpenMP runtime conflict with XGBoost on
# macOS arm64 when both libraries are used in the same process.
torch.set_num_threads(1)

from fraud_ml.config import LogisticConfig, MLPConfig, XGBConfig  # noqa: E402


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_dummy() -> DummyClassifier:
    return DummyClassifier(strategy="prior")


def build_logistic(
    cfg: LogisticConfig, seed: int, class_weight: str | None = None
) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=cfg.C,
                    max_iter=cfg.max_iter,
                    class_weight=class_weight,
                    random_state=seed,
                ),
            ),
        ]
    )


def build_xgb(
    cfg: XGBConfig, seed: int, scale_pos_weight: float = 1.0
) -> Any:
    if XGBClassifier is None:  # pragma: no cover
        raise ImportError("xgboost is not available")
    return XGBClassifier(
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        learning_rate=cfg.learning_rate,
        subsample=cfg.subsample,
        colsample_bytree=cfg.colsample_bytree,
        min_child_weight=cfg.min_child_weight,
        reg_lambda=cfg.reg_lambda,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=seed,
        n_jobs=cfg.n_jobs,
        verbosity=0,
    )


class _MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dims: list[int], dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for width in hidden_dims:
            layers.extend(
                [nn.Linear(prev, width), nn.ReLU(), nn.Dropout(dropout)]
            )
            prev = width
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class TorchMLPClassifier:
    """Standard-scaled PyTorch MLP for binary classification (CPU friendly)."""

    def __init__(
        self,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 2048,
        max_epochs: int = 12,
        patience: int = 3,
        seed: int = 42,
        pos_weight: float | None = None,
    ) -> None:
        self.hidden_dims = list(hidden_dims or [64, 32])
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.seed = seed
        self.pos_weight = pos_weight
        self.scaler_: StandardScaler | None = None
        self.model_: _MLP | None = None
        self.best_epoch_: int = 0
        self.history_: list[dict[str, float]] = []

    @staticmethod
    def _to_numpy(X: Any) -> np.ndarray:
        if hasattr(X, "to_numpy"):
            return np.asarray(X.to_numpy(), dtype=np.float32)
        return np.asarray(X, dtype=np.float32)

    def _forward_probs(self, X_arr: np.ndarray) -> np.ndarray:
        assert self.scaler_ is not None and self.model_ is not None
        scaled = self.scaler_.transform(X_arr).astype(np.float32)
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(torch.from_numpy(scaled))
            probs = torch.sigmoid(logits).numpy()
        return probs.astype(float)

    def fit(
        self,
        X: Any,
        y: Any,
        X_val: Any | None = None,
        y_val: Any | None = None,
    ) -> TorchMLPClassifier:
        set_seed(self.seed)
        X_arr = self._to_numpy(X)
        y_arr = np.asarray(y, dtype=np.float32)
        self.scaler_ = StandardScaler().fit(X_arr)
        scaled = self.scaler_.transform(X_arr).astype(np.float32)

        self.model_ = _MLP(self.scaler_.n_features_in_, self.hidden_dims, self.dropout)
        optimizer = torch.optim.Adam(
            self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        if self.pos_weight is not None:
            loss_fn: nn.Module = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([float(self.pos_weight)], dtype=torch.float32)
            )
        else:
            loss_fn = nn.BCEWithLogitsLoss()

        X_t = torch.from_numpy(scaled)
        y_t = torch.from_numpy(y_arr)
        generator = torch.Generator().manual_seed(self.seed)
        n = len(X_arr)
        best_state = copy.deepcopy(self.model_.state_dict())
        best_score = -np.inf
        bad_epochs = 0
        self.history_ = []

        for epoch in range(1, self.max_epochs + 1):
            self.model_.train()
            perm = torch.randperm(n, generator=generator)
            epoch_loss = 0.0
            n_batches = 0
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                optimizer.zero_grad()
                logits = self.model_(X_t[idx])
                loss = loss_fn(logits, y_t[idx])
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
                n_batches += 1
            train_loss = epoch_loss / max(n_batches, 1)

            if X_val is not None and y_val is not None:
                val_probs = self._forward_probs(self._to_numpy(X_val))
                val_ap = float(average_precision_score(np.asarray(y_val).astype(int),
                                                       val_probs))
                self.history_.append(
                    {"epoch": epoch, "train_loss": train_loss, "val_pr_auc": val_ap}
                )
                if val_ap > best_score + 1e-6:
                    best_score = val_ap
                    best_state = copy.deepcopy(self.model_.state_dict())
                    self.best_epoch_ = epoch
                    bad_epochs = 0
                else:
                    bad_epochs += 1
                    if bad_epochs >= self.patience:
                        break
            else:
                self.history_.append({"epoch": epoch, "train_loss": train_loss})
                best_state = copy.deepcopy(self.model_.state_dict())
                self.best_epoch_ = epoch

        if self.model_ is not None:
            self.model_.load_state_dict(best_state)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        if self.model_ is None or self.scaler_ is None:
            raise RuntimeError("TorchMLPClassifier must be fitted before predict_proba")
        probs = self._forward_probs(self._to_numpy(X))
        return np.column_stack([1.0 - probs, probs])


def build_mlp(
    cfg: MLPConfig, seed: int, pos_weight: float | None = None
) -> TorchMLPClassifier:
    return TorchMLPClassifier(
        hidden_dims=cfg.hidden_dims,
        dropout=cfg.dropout,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        batch_size=cfg.batch_size,
        max_epochs=cfg.max_epochs,
        patience=cfg.patience,
        seed=seed,
        pos_weight=pos_weight,
    )


class CalibratedModel:
    """Wrap a fitted classifier with a probability calibrator fitted on validation.

    method: "none" (raw probabilities clipped), "sigmoid" (Platt scaling on the
    predicted probability) or "isotonic" (monotonic regression).
    """

    def __init__(self, base_model: Any, method: str = "none") -> None:
        if method not in {"none", "sigmoid", "isotonic"}:
            raise ValueError(f"Unknown calibration method: {method}")
        self.base_model = base_model
        self.method = method
        self.calibrator: Any | None = None

    def raw_proba(self, X: Any) -> np.ndarray:
        probs = np.asarray(self.base_model.predict_proba(X))[:, 1]
        return np.clip(probs.astype(float), 1e-12, 1 - 1e-12)

    def _apply_calibrator(self, raw: np.ndarray) -> np.ndarray:
        if self.method == "none" or self.calibrator is None:
            return raw
        if self.method == "sigmoid":
            return np.asarray(self.calibrator.predict_proba(raw.reshape(-1, 1))[:, 1])
        return np.asarray(self.calibrator.predict(raw))

    def fit_calibrator(self, X_val: Any, y_val: Any) -> CalibratedModel:
        raw = self.raw_proba(X_val)
        y = np.asarray(y_val).astype(int)
        if self.method == "sigmoid":
            calibrator = LogisticRegression(C=1e6, max_iter=1000, solver="lbfgs")
            calibrator.fit(raw.reshape(-1, 1), y)
            self.calibrator = calibrator
        elif self.method == "isotonic":
            calibrator_iso = IsotonicRegression(
                out_of_bounds="clip", y_min=0.0, y_max=1.0
            )
            calibrator_iso.fit(raw, y)
            self.calibrator = calibrator_iso
        else:
            self.calibrator = None
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        raw = self.raw_proba(X)
        calibrated = np.clip(self._apply_calibrator(raw), 0.0, 1.0)
        return np.column_stack([1.0 - calibrated, calibrated])
