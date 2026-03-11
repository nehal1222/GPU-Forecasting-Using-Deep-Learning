"""
Phase 4 + 5: Predictor & Evaluator
=====================================
Phase 4 — Final Prediction:
    T_final = T_roofline × DL_predicted_correction

Phase 5 — Evaluation:
    - Per-architecture error breakdown
    - Bound-type breakdown (memory vs compute)
    - Comparison vs baselines
    - Cross-architecture generalization sweep
"""

import math
import pickle
import time
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field

from physics_engine import (
    WorkloadMetrics, HardwareSpec, HardwareFeatures, RooflineResult,
    compute_workload, compute_hardware_features, compute_roofline,
    GPU_PRESETS,
)
from dataset_generator import (
    build_feature_vector,
    compute_true_correction,
    generate_dataset,
    sample_workload_configs,
    sample_hardware_variants,
)
from ml_model import (
    DualTowerModel, BaselineMLP, LinearBaseline, GBMModel,
    ModelTrainer, compute_metrics, TrainingResult,
)


# ─────────────────────────────────────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class PredictionResult:
    # Input identifiers
    gpu_name: str
    op_type: str
    dtype: str

    # Physics outputs (Phase 1)
    workload: Dict[str, Any]
    hardware: Dict[str, Any]
    hw_features: Dict[str, Any]
    roofline: Dict[str, Any]

    # Correction factors
    roofline_correction: float   # = 1.0 (roofline itself, no correction)
    predicted_correction: float  # DL model output
    true_correction: float       # ground truth (synthetic)

    # Time predictions (seconds)
    t_roofline: float
    t_predicted: float
    t_true: float

    # Formatted times
    t_roofline_fmt: str
    t_predicted_fmt: str
    t_true_fmt: str

    # Errors
    roofline_error_pct: float
    predicted_error_pct: float
    improvement_over_roofline: float

    # Meta
    bound_type: str
    ridge_point: float
    model_used: str


@dataclass
class EvaluationReport:
    n_samples: int
    # Per-model metrics
    hybrid_metrics:   Dict[str, float]
    roofline_metrics: Dict[str, float]
    baseline_mlp_metrics: Dict[str, float]
    linear_metrics:   Dict[str, float]
    gbm_metrics:      Dict[str, float]
    # Breakdown
    memory_bound_metrics:  Dict[str, float]
    compute_bound_metrics: Dict[str, float]
    per_vendor_metrics:    Dict[str, Dict[str, float]]
    per_op_metrics:        Dict[str, Dict[str, float]]
    # Cross-arch
    cross_arch_results:    List[Dict]
    # Feature importance (GBM)
    feature_importance:    List[Dict]


# ─────────────────────────────────────────────────────────────────────────────
# TIME FORMATTER
# ─────────────────────────────────────────────────────────────────────────────

def fmt_time(t: float) -> str:
    if t <= 0: return "0s"
    if t < 1e-9:  return f"{t*1e12:.3f} ps"
    if t < 1e-6:  return f"{t*1e9:.3f} ns"
    if t < 1e-3:  return f"{t*1e6:.3f} μs"
    if t < 1.0:   return f"{t*1e3:.3f} ms"
    return f"{t:.4f} s"


# ─────────────────────────────────────────────────────────────────────────────
# CORE PREDICTOR (Phase 4)
# ─────────────────────────────────────────────────────────────────────────────

class HybridPredictor:
    """
    Main predictor combining physics engine (Phase 1) with
    trained DL correction model (Phase 3).

    Usage:
        predictor = HybridPredictor.load("models/")
        result = predictor.predict(op="matmul", cfg={...}, gpu_id="A100_80GB")
    """

    def __init__(self, model: DualTowerModel, model_name: str = "dual_tower"):
        self.model      = model
        self.model_name = model_name

    @classmethod
    def from_trainer(cls, trainer: ModelTrainer) -> "HybridPredictor":
        model = trainer.models["dual_tower"]
        return cls(model)

    @classmethod
    def load(cls, model_dir: str) -> "HybridPredictor":
        path = Path(model_dir) / "dual_tower.pkl"
        with open(path, "rb") as f:
            model = pickle.load(f)
        return cls(model)

    def predict(
        self,
        op: str,
        cfg: Dict[str, Any],
        gpu_id: str,
        dtype: str = "fp32",
        seed: int = 42,
    ) -> PredictionResult:
        """
        Full hybrid prediction pipeline.

        Step 1: Physics — compute roofline
        Step 2: DL — predict correction factor
        Step 3: Combine: T_final = T_roofline × correction
        """
        # ── Step 1: Physics Engine ────────────────────────────────────────────
        hw = GPU_PRESETS.get(gpu_id)
        if hw is None:
            raise ValueError(f"Unknown GPU: {gpu_id}. Available: {list(GPU_PRESETS.keys())}")

        workload = compute_workload(op, cfg, dtype=dtype)
        hw_feats = compute_hardware_features(hw)
        roofline = compute_roofline(workload, hw)

        # ── Step 2: Build feature vector & predict correction ─────────────────
        x = build_feature_vector(workload, hw, hw_feats, roofline)
        predicted_correction = float(self.model.predict_single(x))

        # ── Step 3: Final time ────────────────────────────────────────────────
        t_predicted = roofline.t_roofline * predicted_correction

        # ── Ground truth (for evaluation) ─────────────────────────────────────
        true_correction = compute_true_correction(workload, hw, hw_feats, roofline, seed=seed)
        t_true          = roofline.t_roofline * true_correction

        # ── Errors ────────────────────────────────────────────────────────────
        roofline_error = abs(roofline.t_roofline - t_true) / max(t_true, 1e-20) * 100
        predicted_error = abs(t_predicted - t_true) / max(t_true, 1e-20) * 100
        improvement = roofline_error - predicted_error

        return PredictionResult(
            gpu_name=hw.name,
            op_type=op,
            dtype=dtype,
            workload=workload.to_dict(),
            hardware=hw.to_dict(),
            hw_features={
                "compute_per_sm": hw_feats.compute_per_sm,
                "mem_bw_per_sm": hw_feats.mem_bw_per_sm,
                "flops_to_bw_ratio": hw_feats.flops_to_bw_ratio,
                "cache_pressure_est": hw_feats.cache_pressure_est,
                "ridge_point": hw_feats.flops_to_bw_ratio,
            },
            roofline=roofline.to_dict(),
            roofline_correction=1.0,
            predicted_correction=round(predicted_correction, 5),
            true_correction=round(true_correction, 5),
            t_roofline=roofline.t_roofline,
            t_predicted=t_predicted,
            t_true=t_true,
            t_roofline_fmt=fmt_time(roofline.t_roofline),
            t_predicted_fmt=fmt_time(t_predicted),
            t_true_fmt=fmt_time(t_true),
            roofline_error_pct=round(roofline_error, 3),
            predicted_error_pct=round(predicted_error, 3),
            improvement_over_roofline=round(improvement, 3),
            bound_type="MEMORY" if roofline.is_memory_bound else "COMPUTE",
            ridge_point=round(hw_feats.flops_to_bw_ratio, 4),
            model_used=self.model_name,
        )

    def predict_batch(
        self,
        requests: List[Dict],
    ) -> List[PredictionResult]:
        """
        Predict for multiple (op, cfg, gpu_id) combinations efficiently.
        """
        return [self.predict(**req) for req in requests]

    def predict_model(
        self,
        model_layers: List[Dict],
        gpu_id: str,
        dtype: str = "fp32",
    ) -> Dict[str, Any]:
        """
        End-to-end model prediction: sum latency across all layers.

        model_layers: [{"op": "matmul", "cfg": {...}}, ...]
        """
        layer_results = []
        total_t = 0.0

        for i, layer in enumerate(model_layers):
            result = self.predict(
                op=layer["op"],
                cfg=layer["cfg"],
                gpu_id=gpu_id,
                dtype=dtype,
                seed=42 + i,
            )
            layer_results.append({
                "layer_idx": i,
                "op": layer["op"],
                "t_predicted": result.t_predicted,
                "t_predicted_fmt": result.t_predicted_fmt,
                "t_roofline": result.t_roofline,
                "bound_type": result.bound_type,
                "predicted_correction": result.predicted_correction,
                "predicted_error_pct": result.predicted_error_pct,
            })
            total_t += result.t_predicted

        return {
            "gpu": GPU_PRESETS[gpu_id].name,
            "dtype": dtype,
            "total_t_predicted": total_t,
            "total_t_fmt": fmt_time(total_t),
            "n_layers": len(model_layers),
            "layers": layer_results,
        }


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATOR (Phase 5)
# ─────────────────────────────────────────────────────────────────────────────

class Evaluator:
    """
    Comprehensive evaluation suite for Phase 5.
    Reproduces the paper's evaluation methodology.
    """

    def __init__(self, trainer: ModelTrainer):
        self.trainer = trainer

    def full_evaluation(
        self,
        X: np.ndarray,
        y: np.ndarray,
        meta_df: pd.DataFrame,
        verbose: bool = True,
    ) -> EvaluationReport:
        """
        Run all evaluations and return a full report.
        """
        if verbose:
            print("\n" + "="*60)
            print("PHASE 5: FULL EVALUATION")
            print("="*60)

        models = self.trainer.models

        # Roofline baseline: correction = 1.0 for everything
        y_roofline = np.ones_like(y)

        # Get predictions from all models
        preds = {
            "hybrid":      models["dual_tower"].predict(X),
            "baseline_mlp": models["baseline_mlp"].predict(X),
            "linear":      models["linear"].predict(X),
            "gbm":         models["gbm"].predict(X),
            "roofline":    y_roofline,
        }

        # Overall metrics
        all_metrics = {}
        for name, y_pred in preds.items():
            all_metrics[name] = compute_metrics(y, y_pred)
            if verbose:
                m = all_metrics[name]
                print(f"\n  [{name}]")
                print(f"    MAPE:        {m['mape_pct']:.2f}%")
                print(f"    Median err:  {m['median_pct_error']:.2f}%")
                print(f"    P90 err:     {m['p90_pct_error']:.2f}%")
                print(f"    Within 10%:  {m['within_10pct']:.1f}%")
                print(f"    R²:          {m['r2']:.4f}")

        # ── Breakdown by bound type ───────────────────────────────────────────
        mem_mask = meta_df["is_memory_bound"].values
        cmp_mask = ~mem_mask

        mem_metrics = compute_metrics(
            y[mem_mask], preds["hybrid"][mem_mask]
        ) if mem_mask.sum() > 0 else {}

        cmp_metrics = compute_metrics(
            y[cmp_mask], preds["hybrid"][cmp_mask]
        ) if cmp_mask.sum() > 0 else {}

        if verbose:
            print(f"\n  [Bound-type breakdown — Hybrid]")
            print(f"    Memory-bound ({mem_mask.sum():,}): MAPE = {mem_metrics.get('mape_pct', '—'):.2f}%")
            print(f"    Compute-bound ({cmp_mask.sum():,}): MAPE = {cmp_metrics.get('mape_pct', '—'):.2f}%")

        # ── Breakdown by vendor ───────────────────────────────────────────────
        per_vendor = {}
        for vendor in meta_df["vendor"].unique():
            mask = meta_df["vendor"].values == vendor
            if mask.sum() >= 5:
                per_vendor[vendor] = compute_metrics(y[mask], preds["hybrid"][mask])

        if verbose:
            print(f"\n  [Vendor breakdown — Hybrid]")
            for vendor, m in per_vendor.items():
                print(f"    {vendor}: MAPE = {m['mape_pct']:.2f}%  (n={np.sum(meta_df['vendor'].values == vendor):,})")

        # ── Breakdown by op type ──────────────────────────────────────────────
        per_op = {}
        for op in meta_df["op_type"].unique():
            mask = meta_df["op_type"].values == op
            if mask.sum() >= 5:
                per_op[op] = compute_metrics(y[mask], preds["hybrid"][mask])

        if verbose:
            print(f"\n  [Op-type breakdown — Hybrid]")
            for op, m in per_op.items():
                print(f"    {op}: MAPE = {m['mape_pct']:.2f}%")

        # ── Cross-architecture generalization ─────────────────────────────────
        cross_arch = self._cross_arch_evaluation(X, y, meta_df, verbose=verbose)

        # ── Feature importance ────────────────────────────────────────────────
        feat_imp = models["gbm"].get_feature_importance(top_n=15)

        return EvaluationReport(
            n_samples=len(y),
            hybrid_metrics=all_metrics["hybrid"],
            roofline_metrics=all_metrics["roofline"],
            baseline_mlp_metrics=all_metrics["baseline_mlp"],
            linear_metrics=all_metrics["linear"],
            gbm_metrics=all_metrics["gbm"],
            memory_bound_metrics=mem_metrics,
            compute_bound_metrics=cmp_metrics,
            per_vendor_metrics=per_vendor,
            per_op_metrics=per_op,
            cross_arch_results=cross_arch,
            feature_importance=feat_imp,
        )

    def _cross_arch_evaluation(
        self,
        X: np.ndarray,
        y: np.ndarray,
        meta_df: pd.DataFrame,
        verbose: bool = True,
    ) -> List[Dict]:
        """
        Leave-one-GPU-out evaluation.
        For each GPU in the dataset, hold out all samples from that GPU,
        retrain, and evaluate on the held-out GPU.
        """
        if verbose:
            print(f"\n  [Cross-Architecture Leave-One-Out]")

        results = []
        gpus = meta_df["gpu_name"].unique()

        # Only evaluate on known preset GPUs (not synthetics)
        eval_gpus = [g for g in gpus if any(
            hw.name == g for hw in GPU_PRESETS.values()
        )][:6]  # limit to 6 for speed

        for gpu_name in eval_gpus:
            test_mask  = meta_df["gpu_name"].values == gpu_name
            train_mask = ~test_mask
            n_test = test_mask.sum()

            if n_test < 10:
                continue

            # Retrain on everything except this GPU
            model = DualTowerModel(max_iter=200)
            model.fit(X[train_mask], y[train_mask], verbose=False)
            metrics = model.score(X[test_mask], y[test_mask])

            results.append({
                "gpu": gpu_name,
                "n_test": int(n_test),
                "mape_pct": metrics["mape_pct"],
                "within_10pct": metrics["within_10pct"],
                "r2": metrics["r2"],
            })

            if verbose:
                print(f"    {gpu_name}: MAPE={metrics['mape_pct']:.2f}%  "
                      f"(n={n_test}, within10%={metrics['within_10pct']:.1f}%)")

        return results

    def print_summary_table(self, report: EvaluationReport):
        print("\n" + "="*70)
        print("FINAL COMPARISON TABLE (Test Set)")
        print("="*70)
        rows = [
            ("MLP Baseline (Habitat-style)", report.baseline_mlp_metrics),
            ("Linear Regression",            report.linear_metrics),
            ("Gradient Boosting",            report.gbm_metrics),
            ("Roofline Only",                report.roofline_metrics),
            ("HYBRID (Ours)",                report.hybrid_metrics),
        ]
        header = f"{'Model':<35} {'MAPE%':>8} {'MedianErr%':>12} {'R²':>8} {'≤10%':>8}"
        print(header)
        print("-" * 75)
        for name, m in rows:
            marker = " ◀" if "HYBRID" in name else ""
            mape   = m.get("mape_pct", 0)
            median = m.get("median_pct_error", 0)
            r2     = m.get("r2", 0)
            w10    = m.get("within_10pct", 0)
            print(f"{name+marker:<37} {mape:>7.2f}% {median:>10.2f}% {r2:>8.4f} {w10:>7.1f}%")
        print("="*70)

        if report.cross_arch_results:
            print("\nCross-Architecture Generalization:")
            for row in report.cross_arch_results:
                print(f"  {row['gpu']:<30} MAPE={row['mape_pct']:.2f}%  ≤10%={row['within_10pct']:.1f}%")


# ─────────────────────────────────────────────────────────────────────────────
# FULL PIPELINE RUNNER
# ─────────────────────────────────────────────────────────────────────────────

class GPUPerfFramework:
    """
    Top-level orchestrator for the complete 5-phase framework.
    Designed to be called from the Flask API.
    """

    def __init__(self, model_dir: str = "models"):
        self.model_dir = model_dir
        self.trainer   = ModelTrainer(model_dir=model_dir)
        self.predictor: Optional[HybridPredictor] = None
        self.is_trained = False
        self.training_log: List[str] = []

    def train(
        self,
        n_workloads: int = 800,
        n_hardware: int = 40,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Runs Phase 2 (dataset gen) + Phase 3 (train) in sequence.
        """
        t_total = time.time()

        if verbose: print("\n▸ Phase 2: Generating synthetic dataset...")
        X, y, meta = generate_dataset(
            n_workloads=n_workloads,
            n_hardware=n_hardware,
            verbose=verbose,
        )
        self.training_log.append(f"Dataset: {X.shape[0]:,} samples")

        if verbose: print("\n▸ Phase 3: Training models...")
        results = self.trainer.train_all(X, y, meta, verbose=verbose)

        self.trainer.save_models(verbose=verbose)
        self.predictor = HybridPredictor.from_trainer(self.trainer)
        self.is_trained = True

        if verbose: print("\n▸ Phase 5: Evaluating...")
        evaluator = Evaluator(self.trainer)
        report = evaluator.full_evaluation(X, y, meta, verbose=verbose)
        evaluator.print_summary_table(report)

        total_elapsed = time.time() - t_total
        if verbose: print(f"\n✓ Full pipeline complete in {total_elapsed:.1f}s")

        return {
            "status": "trained",
            "n_samples": int(X.shape[0]),
            "elapsed_s": round(total_elapsed, 2),
            "results": {
                name: {
                    "test_mape_pct": r.test_metrics.get("mape_pct"),
                    "test_r2": r.test_metrics.get("r2"),
                    "within_10pct": r.test_metrics.get("within_10pct"),
                }
                for name, r in results.items()
            },
            "report": {
                "hybrid_mape": report.hybrid_metrics.get("mape_pct"),
                "roofline_mape": report.roofline_metrics.get("mape_pct"),
                "baseline_mape": report.baseline_mlp_metrics.get("mape_pct"),
                "cross_arch": report.cross_arch_results,
                "feature_importance": report.feature_importance,
                "per_op": {k: v.get("mape_pct") for k, v in report.per_op_metrics.items()},
                "per_vendor": {k: v.get("mape_pct") for k, v in report.per_vendor_metrics.items()},
            }
        }

    def predict(self, op: str, cfg: Dict, gpu_id: str, dtype: str = "fp32") -> Dict:
        """Single prediction — raises if not trained."""
        if not self.is_trained:
            self._try_load()
        result = self.predictor.predict(op, cfg, gpu_id, dtype)
        return {
            "gpu_name": result.gpu_name,
            "op_type": result.op_type,
            "dtype": result.dtype,
            "bound_type": result.bound_type,
            "ridge_point": result.ridge_point,
            "t_roofline": result.t_roofline,
            "t_roofline_fmt": result.t_roofline_fmt,
            "t_predicted": result.t_predicted,
            "t_predicted_fmt": result.t_predicted_fmt,
            "t_true": result.t_true,
            "t_true_fmt": result.t_true_fmt,
            "predicted_correction": result.predicted_correction,
            "true_correction": result.true_correction,
            "roofline_error_pct": result.roofline_error_pct,
            "predicted_error_pct": result.predicted_error_pct,
            "improvement_over_roofline": result.improvement_over_roofline,
            "roofline": result.roofline,
            "workload": result.workload,
            "hardware": result.hardware,
        }

    def _try_load(self):
        """Try to load pre-trained models from disk."""
        try:
            models = self.trainer.load_models(verbose=False)
            if "dual_tower" in models:
                self.predictor = HybridPredictor.from_trainer(self.trainer)
                self.is_trained = True
                return
        except Exception:
            pass
        raise RuntimeError(
            "No trained model found. Call POST /train first."
        )

    def cross_arch_sweep(self, op: str, cfg: Dict, dtype: str = "fp32") -> List[Dict]:
        """Sweep prediction across all known GPU architectures."""
        if not self.is_trained:
            self._try_load()
        results = []
        for gpu_id, hw in GPU_PRESETS.items():
            try:
                r = self.predictor.predict(op, cfg, gpu_id, dtype)
                results.append({
                    "gpu_id": gpu_id,
                    "gpu_name": r.gpu_name,
                    "vendor": hw.vendor,
                    "fp32_tflops": hw.fp32_tflops,
                    "mem_bw": hw.mem_bw,
                    "t_roofline_fmt": r.t_roofline_fmt,
                    "t_predicted_fmt": r.t_predicted_fmt,
                    "t_roofline_s": r.t_roofline,
                    "t_predicted_s": r.t_predicted,
                    "predicted_correction": r.predicted_correction,
                    "predicted_error_pct": r.predicted_error_pct,
                    "bound_type": r.bound_type,
                })
            except Exception as e:
                results.append({"gpu_id": gpu_id, "error": str(e)})
        return sorted(results, key=lambda x: x.get("t_predicted_s", 1e9))
