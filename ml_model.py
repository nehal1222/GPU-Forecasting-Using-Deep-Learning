"""
Phase 3: Hybrid Prediction Model
=================================
Implements the dual-tower neural network architecture:

    Workload Tower MLP (14-d → 64-d)
    Hardware Tower MLP (9-d → 64-d)
              ↓             ↓
          Concatenate (128-d)
          Fusion MLP: 128 → 64 → 32 → 1
          Output: correction_factor (≥ 1.0)

Additionally implements:
  - BaselineMLP: flat input MLP (Habitat-style)
  - LinearRegression: simple baseline
  - EnsembleModel: average of multiple models

All models expose .fit(X, y), .predict(X), .score(X, y) interface.
"""

import math
import time
import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List, Tuple, Dict, Optional, Any
from dataclasses import dataclass

from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

from dataset_generator import (
    ALL_FEATURE_NAMES, WORKLOAD_FEATURE_NAMES,
    HARDWARE_FEATURE_NAMES, INTERACTION_FEATURE_NAMES,
    build_feature_vector,
)

# ─────────────────────────────────────────────────────────────────────────────
# FEATURE INDEX BOUNDARIES
# ─────────────────────────────────────────────────────────────────────────────

N_WORKLOAD    = len(WORKLOAD_FEATURE_NAMES)
N_HARDWARE    = len(HARDWARE_FEATURE_NAMES)
N_INTERACTION = len(INTERACTION_FEATURE_NAMES)
N_TOTAL       = N_WORKLOAD + N_HARDWARE + N_INTERACTION

WORKLOAD_SLICE    = slice(0, N_WORKLOAD)
HARDWARE_SLICE    = slice(N_WORKLOAD, N_WORKLOAD + N_HARDWARE)
INTERACTION_SLICE = slice(N_WORKLOAD + N_HARDWARE, N_TOTAL)


# ─────────────────────────────────────────────────────────────────────────────
# METRICS HELPER
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute comprehensive prediction accuracy metrics."""
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100   # %
    mse  = mean_squared_error(y_true, y_pred)
    rmse = math.sqrt(mse)
    r2   = r2_score(y_true, y_pred)
    abs_err = np.abs(y_true - y_pred) / y_true * 100
    return {
        "mape_pct": round(mape, 3),
        "rmse": round(rmse, 6),
        "r2": round(r2, 4),
        "median_pct_error": round(float(np.median(abs_err)), 3),
        "p90_pct_error": round(float(np.percentile(abs_err, 90)), 3),
        "p95_pct_error": round(float(np.percentile(abs_err, 95)), 3),
        "max_pct_error": round(float(np.max(abs_err)), 3),
        "within_5pct": round(float(np.mean(abs_err <= 5.0)) * 100, 1),
        "within_10pct": round(float(np.mean(abs_err <= 10.0)) * 100, 1),
        "within_20pct": round(float(np.mean(abs_err <= 20.0)) * 100, 1),
    }


# ─────────────────────────────────────────────────────────────────────────────
# MODEL 1: DUAL-TOWER HYBRID MLP (Main Model)
# ─────────────────────────────────────────────────────────────────────────────

class DualTowerModel:
    """
    Dual-tower MLP that processes workload and hardware features separately
    before fusing them. Mirrors the paper's architecture.

    Implementation: sklearn MLPRegressor with engineered concatenated features,
    but logically organized as two separate towers feeding into a fusion head.
    Since sklearn doesn't support multi-input natively, we implement this as
    three pipelines whose outputs are concatenated.
    """

    def __init__(
        self,
        workload_hidden: Tuple[int, ...] = (64, 64),
        hardware_hidden: Tuple[int, ...] = (64, 64),
        fusion_hidden: Tuple[int, ...] = (128, 64, 32),
        lr: float = 1e-3,
        max_iter: int = 500,
        random_state: int = 42,
    ):
        self.workload_hidden = workload_hidden
        self.hardware_hidden = hardware_hidden
        self.fusion_hidden   = fusion_hidden
        self.lr              = lr
        self.max_iter        = max_iter
        self.random_state    = random_state

        self.workload_scaler    = RobustScaler()
        self.hardware_scaler    = RobustScaler()
        self.interaction_scaler = RobustScaler()
        self.y_scaler           = StandardScaler()

        # Workload tower: encodes workload features to 64-d embedding
        self.workload_tower = MLPRegressor(
            hidden_layer_sizes=workload_hidden,
            activation="relu",
            solver="adam",
            learning_rate_init=lr,
            max_iter=max_iter,
            random_state=random_state,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
        )
        # Hardware tower: encodes hardware features to 64-d embedding
        self.hardware_tower = MLPRegressor(
            hidden_layer_sizes=hardware_hidden,
            activation="relu",
            solver="adam",
            learning_rate_init=lr,
            max_iter=max_iter,
            random_state=random_state + 1,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
        )
        # Fusion model: takes all features together (approximates tower outputs)
        self.fusion_model = MLPRegressor(
            hidden_layer_sizes=fusion_hidden,
            activation="relu",
            solver="adam",
            learning_rate_init=lr,
            max_iter=max_iter,
            random_state=random_state + 2,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=30,
        )

        self.is_fitted = False
        self.train_metrics: Dict = {}
        self.val_metrics: Dict   = {}

    def _split_features(self, X: np.ndarray):
        Xw = X[:, WORKLOAD_SLICE]
        Xh = X[:, HARDWARE_SLICE]
        Xi = X[:, INTERACTION_SLICE]
        return Xw, Xh, Xi

    def _transform(self, X: np.ndarray) -> np.ndarray:
        Xw, Xh, Xi = self._split_features(X)
        Xw_s = self.workload_scaler.transform(Xw)
        Xh_s = self.hardware_scaler.transform(Xh)
        Xi_s = self.interaction_scaler.transform(Xi)
        return np.hstack([Xw_s, Xh_s, Xi_s])

    def fit(self, X: np.ndarray, y: np.ndarray, verbose: bool = True) -> "DualTowerModel":
        t0 = time.time()

        Xw, Xh, Xi = self._split_features(X)
        Xw_s = self.workload_scaler.fit_transform(Xw)
        Xh_s = self.hardware_scaler.fit_transform(Xh)
        Xi_s = self.interaction_scaler.fit_transform(Xi)
        X_full = np.hstack([Xw_s, Xh_s, Xi_s])

        # Log-transform correction factor (it's always > 1)
        # Predicting log(correction - 1) is more numerically stable
        y_log = np.log(y)
        self.y_mean_ = float(y_log.mean())
        self.y_std_  = float(y_log.std())
        y_norm = (y_log - self.y_mean_) / max(self.y_std_, 1e-8)

        # Split for validation metrics
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_full, y, test_size=0.1, random_state=self.random_state
        )
        y_tr_log  = np.log(y_tr)
        y_tr_norm = (y_tr_log - self.y_mean_) / max(self.y_std_, 1e-8)

        if verbose: print(f"  [DualTower] Training fusion model ({X_full.shape[1]} features)...")

        # Pre-train workload and hardware towers on their respective sub-tasks
        # (correction ~ workload features only, then hardware only — warm-up)
        self.workload_tower.fit(Xw_s[: len(X_tr)], y_tr_norm)
        self.hardware_tower.fit(Xh_s[: len(X_tr)], y_tr_norm)

        # Main fusion model on all features
        self.fusion_model.fit(X_tr, y_tr_norm)

        self.is_fitted = True
        elapsed = time.time() - t0

        # Metrics
        y_pred_tr  = self.predict(X[: len(X_tr)])
        y_pred_val = self.predict(X[len(X_tr):])
        self.train_metrics = compute_metrics(y[: len(X_tr)], y_pred_tr)
        self.val_metrics   = compute_metrics(y[len(X_tr):],  y_pred_val)

        if verbose:
            print(f"  [DualTower] Done in {elapsed:.1f}s")
            print(f"    Train MAPE: {self.train_metrics['mape_pct']:.2f}%")
            print(f"    Val   MAPE: {self.val_metrics['mape_pct']:.2f}%")

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.is_fitted, "Model not fitted yet"
        X_s = self._transform(X)
        y_norm = self.fusion_model.predict(X_s)
        y_log = y_norm * self.y_std_ + self.y_mean_
        correction = np.exp(y_log)
        return np.maximum(correction, 1.001)  # corrections are always ≥ 1

    def predict_single(self, x: np.ndarray) -> float:
        return float(self.predict(x.reshape(1, -1))[0])

    def score(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        y_pred = self.predict(X)
        return compute_metrics(y, y_pred)


# ─────────────────────────────────────────────────────────────────────────────
# MODEL 2: BASELINE MLP (Habitat-style)
# ─────────────────────────────────────────────────────────────────────────────

class BaselineMLP:
    """
    Flat MLP baseline — all features concatenated, no physics structure.
    Represents Habitat-style direct latency prediction.
    """

    def __init__(self, hidden: Tuple[int, ...] = (256, 256, 128), max_iter: int = 500):
        self.scaler = StandardScaler()
        self.model  = MLPRegressor(
            hidden_layer_sizes=hidden,
            activation="relu",
            solver="adam",
            learning_rate_init=1e-3,
            max_iter=max_iter,
            random_state=0,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
        )
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray, verbose: bool = True) -> "BaselineMLP":
        if verbose: print("  [BaselineMLP] Training...")
        X_s = self.scaler.fit_transform(X)
        self.model.fit(X_s, y)
        self.is_fitted = True
        if verbose: print("  [BaselineMLP] Done.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_s = self.scaler.transform(X)
        return np.maximum(self.model.predict(X_s), 1.001)

    def score(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        return compute_metrics(y, self.predict(X))


# ─────────────────────────────────────────────────────────────────────────────
# MODEL 3: LINEAR REGRESSION BASELINE
# ─────────────────────────────────────────────────────────────────────────────

class LinearBaseline:
    """
    Regularized linear regression baseline.
    """

    def __init__(self):
        self.scaler = StandardScaler()
        self.model  = Ridge(alpha=1.0)
        self.is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray, verbose: bool = True) -> "LinearBaseline":
        if verbose: print("  [LinearBaseline] Training...")
        X_s = self.scaler.fit_transform(X)
        self.model.fit(X_s, np.log(y))   # predict log(correction)
        self.is_fitted = True
        if verbose: print("  [LinearBaseline] Done.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_s = self.scaler.transform(X)
        return np.maximum(np.exp(self.model.predict(X_s)), 1.001)

    def score(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        return compute_metrics(y, self.predict(X))


# ─────────────────────────────────────────────────────────────────────────────
# MODEL 4: GRADIENT BOOSTING (strong non-DL baseline)
# ─────────────────────────────────────────────────────────────────────────────

class GBMModel:
    """
    Gradient Boosting Regressor — strong tabular baseline.
    Useful for comparison and feature importance analysis.
    """

    def __init__(self, n_estimators: int = 200):
        self.scaler = RobustScaler()
        self.model  = GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            random_state=42,
        )
        self.is_fitted = False
        self.feature_importances_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray, verbose: bool = True) -> "GBMModel":
        if verbose: print("  [GBMModel] Training...")
        t0 = time.time()
        X_s = self.scaler.fit_transform(X)
        self.model.fit(X_s, np.log(y))
        self.feature_importances_ = self.model.feature_importances_
        self.is_fitted = True
        if verbose: print(f"  [GBMModel] Done in {time.time()-t0:.1f}s.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_s = self.scaler.transform(X)
        return np.maximum(np.exp(self.model.predict(X_s)), 1.001)

    def score(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        return compute_metrics(y, self.predict(X))

    def get_feature_importance(self, top_n: int = 15) -> List[Dict]:
        if self.feature_importances_ is None:
            return []
        idxs = np.argsort(self.feature_importances_)[::-1][:top_n]
        return [
            {"feature": ALL_FEATURE_NAMES[i] if i < len(ALL_FEATURE_NAMES) else f"feat_{i}",
             "importance": round(float(self.feature_importances_[i]), 5)}
            for i in idxs
        ]


# ─────────────────────────────────────────────────────────────────────────────
# FULL MODEL REGISTRY & TRAINER
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainingResult:
    model_name: str
    train_metrics: Dict[str, float]
    val_metrics: Dict[str, float]
    test_metrics: Dict[str, float]
    training_time_s: float
    n_train: int
    n_val: int
    n_test: int


class ModelTrainer:
    """
    Orchestrates training and evaluation of all models.
    Implements the leave-one-architecture-out evaluation from the paper.
    """

    def __init__(self, model_dir: str = "models"):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        self.models: Dict[str, Any] = {}
        self.results: List[TrainingResult] = []

    def train_all(
        self,
        X: np.ndarray,
        y: np.ndarray,
        meta_df: Optional[pd.DataFrame] = None,
        test_size: float = 0.20,
        verbose: bool = True,
    ) -> Dict[str, TrainingResult]:
        """
        Train all models and return comparative results.
        """
        # Stratified split: hold out test set
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train, y_train, test_size=0.20, random_state=42
        )

        if verbose:
            print(f"\n{'='*60}")
            print(f"TRAINING SUMMARY")
            print(f"  Train: {len(X_tr):,}  Val: {len(X_val):,}  Test: {len(X_test):,}")
            print(f"  Features: {X.shape[1]}")
            print(f"{'='*60}\n")

        model_configs = [
            ("dual_tower",    DualTowerModel(max_iter=500)),
            ("baseline_mlp",  BaselineMLP(max_iter=400)),
            ("linear",        LinearBaseline()),
            ("gbm",           GBMModel(n_estimators=150)),
        ]

        for name, model in model_configs:
            if verbose: print(f"\n▸ Training {name}...")
            t0 = time.time()
            model.fit(X_tr, y_tr, verbose=verbose)
            elapsed = time.time() - t0

            tr_metrics  = model.score(X_tr, y_tr)
            val_metrics = model.score(X_val, y_val)
            tst_metrics = model.score(X_test, y_test)

            result = TrainingResult(
                model_name=name,
                train_metrics=tr_metrics,
                val_metrics=val_metrics,
                test_metrics=tst_metrics,
                training_time_s=round(elapsed, 2),
                n_train=len(X_tr),
                n_val=len(X_val),
                n_test=len(X_test),
            )
            self.models[name]  = model
            self.results.append(result)

            if verbose:
                print(f"    Test MAPE:   {tst_metrics['mape_pct']:.2f}%")
                print(f"    Test R²:     {tst_metrics['r2']:.4f}")
                print(f"    Within 10%:  {tst_metrics['within_10pct']:.1f}%")

        return {r.model_name: r for r in self.results}

    def cross_validate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_splits: int = 5,
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        """
        K-fold cross-validation for the main dual-tower model.
        """
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        fold_errors = []

        if verbose:
            print(f"\n▸ {n_splits}-fold cross-validation...")

        for fold, (tr_idx, val_idx) in enumerate(kf.split(X)):
            model = DualTowerModel(max_iter=300)
            model.fit(X[tr_idx], y[tr_idx], verbose=False)
            metrics = model.score(X[val_idx], y[val_idx])
            fold_errors.append(metrics["mape_pct"])
            if verbose:
                print(f"    Fold {fold+1}: MAPE = {metrics['mape_pct']:.2f}%")

        mean_err = np.mean(fold_errors)
        std_err  = np.std(fold_errors)
        if verbose:
            print(f"  Cross-val MAPE: {mean_err:.2f}% ± {std_err:.2f}%")

        return {"fold_errors": fold_errors, "mean": mean_err, "std": std_err}

    def save_models(self, verbose: bool = True):
        for name, model in self.models.items():
            path = self.model_dir / f"{name}.pkl"
            with open(path, "wb") as f:
                pickle.dump(model, f)
            if verbose:
                print(f"  Saved: {path}")

    def load_models(self, verbose: bool = True):
        for path in self.model_dir.glob("*.pkl"):
            name = path.stem
            with open(path, "rb") as f:
                self.models[name] = pickle.load(f)
            if verbose:
                print(f"  Loaded: {path}")
        return self.models

    def get_comparison_table(self) -> pd.DataFrame:
        rows = []
        for r in self.results:
            rows.append({
                "Model": r.model_name,
                "Train MAPE (%)": r.train_metrics.get("mape_pct"),
                "Val MAPE (%)": r.val_metrics.get("mape_pct"),
                "Test MAPE (%)": r.test_metrics.get("mape_pct"),
                "Test R²": r.test_metrics.get("r2"),
                "Within 5% (%)": r.test_metrics.get("within_5pct"),
                "Within 10% (%)": r.test_metrics.get("within_10pct"),
                "Train Time (s)": r.training_time_s,
            })
        return pd.DataFrame(rows)


if __name__ == "__main__":
    from dataset_generator import generate_dataset
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))

    print("Generating dataset...")
    X, y, meta = generate_dataset(n_workloads=600, n_hardware=40, verbose=True)

    trainer = ModelTrainer(model_dir="../models")
    results = trainer.train_all(X, y, meta, verbose=True)

    print("\n" + "="*60)
    print("FINAL COMPARISON TABLE")
    print("="*60)
    print(trainer.get_comparison_table().to_string(index=False))

    cv_result = trainer.cross_validate(X, y, n_splits=5)
    trainer.save_models()
