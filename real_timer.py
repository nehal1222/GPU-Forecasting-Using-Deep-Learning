"""
Real Hardware Timer
====================
Collects ACTUAL execution time measurements from your GPU using PyTorch.
Falls back to NumPy CPU timing if no GPU is available.

How it fits into the framework:
─────────────────────────────────────────────────────────
BEFORE (fully synthetic):
    correction = math_formula(workload, hardware)   ← made up

AFTER (real measurements mixed in):
    correction = real_time / roofline_time          ← measured on YOUR GPU

The model then learns the real correction function,
not just a synthetic approximation.
─────────────────────────────────────────────────────────

Usage:
    python real_timer.py              ← runs benchmarks + retrains model
    python real_timer.py --ops all    ← benchmark all operators
    python real_timer.py --save       ← save results to real_timings.csv
"""

import os
import sys
import time
import json
import pickle
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

sys.path.insert(0, os.path.dirname(__file__))

from physics_engine import (
    compute_workload, compute_hardware_features,
    compute_roofline, GPU_PRESETS, HardwareSpec,
)
from dataset_generator import build_feature_vector, ALL_FEATURE_NAMES
from ml_model import DualTowerModel, compute_metrics


# ─────────────────────────────────────────────────────────────────────────────
# DETECT HARDWARE
# ─────────────────────────────────────────────────────────────────────────────

def detect_hardware() -> Dict[str, Any]:
    """
    Detect what hardware is actually available on this machine.
    Returns info about GPU (if any) and CPU.
    """
    info = {
        "has_torch": False,
        "has_cuda": False,
        "has_mps": False,       # Apple Silicon
        "device": "cpu",
        "gpu_name": None,
        "gpu_memory_gb": None,
        "matched_preset": None,
    }

    try:
        import torch
        info["has_torch"] = True

        if torch.cuda.is_available():
            info["has_cuda"] = True
            info["device"] = "cuda"
            info["gpu_name"] = torch.cuda.get_device_name(0)
            mem = torch.cuda.get_device_properties(0).total_memory
            info["gpu_memory_gb"] = round(mem / 1e9, 1)
            print(f"  ✓ CUDA GPU detected: {info['gpu_name']} ({info['gpu_memory_gb']} GB)")

        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            info["has_mps"] = True
            info["device"] = "mps"
            info["gpu_name"] = "Apple Silicon GPU"
            print(f"  ✓ Apple Silicon GPU detected")

        else:
            print(f"  ⚠ No GPU found — using CPU timing (less accurate but still valid)")

    except ImportError:
        print(f"  ⚠ PyTorch not installed — using NumPy CPU timing")
        print(f"    Install with: pip install torch")

    # Try to match detected GPU to a preset
    if info["gpu_name"]:
        name_lower = info["gpu_name"].lower()
        for preset_id, hw in GPU_PRESETS.items():
            if any(kw in name_lower for kw in hw.name.lower().split()):
                info["matched_preset"] = preset_id
                print(f"  ✓ Matched to preset: {preset_id} ({hw.name})")
                break
        if not info["matched_preset"]:
            print(f"  ⚠ GPU not in presets — will create custom spec from device properties")

    return info


def get_gpu_spec_from_device(hw_info: Dict) -> Optional[HardwareSpec]:
    """
    Try to build a HardwareSpec from detected GPU properties.
    Falls back to closest preset if exact match not found.
    """
    if hw_info["matched_preset"]:
        return GPU_PRESETS[hw_info["matched_preset"]]

    if not hw_info["has_cuda"]:
        return None

    try:
        import torch
        props = torch.cuda.get_device_properties(0)
        name = props.name

        # Rough estimates from device properties
        # (real specs would need vendor lookup)
        sm_count    = props.multi_processor_count
        mem_gb      = props.total_memory / 1e9
        clock_mhz   = props.clock_rate / 1000  # KHz → MHz

        # Estimate bandwidth from memory type (rough)
        # HBM2e: ~2 TB/s per stack, GDDR6X: ~1 TB/s per 384-bit bus
        if mem_gb > 40:
            mem_bw_est = 1500.0   # HBM likely
        elif mem_gb > 16:
            mem_bw_est = 700.0
        else:
            mem_bw_est = 400.0

        # Rough TFLOPS from SM count and clock
        fp32_per_sm_per_clock = 128   # typical for Ampere/Ada
        fp32_tflops_est = (sm_count * fp32_per_sm_per_clock *
                           clock_mhz * 1e6 * 2) / 1e12

        return HardwareSpec(
            name=name,
            vendor="NVIDIA" if "NVIDIA" in name or "RTX" in name or "GTX" in name else "Unknown",
            fp32_tflops=round(fp32_tflops_est, 1),
            mem_bw=mem_bw_est,
            sm_count=sm_count,
            l2_cache=round(props.L2_cache_size / 1e6, 1),
            clock_speed=round(clock_mhz / 1000, 2),
        )
    except Exception as e:
        print(f"  Could not build spec from device: {e}")
        return None


# ─────────────────────────────────────────────────────────────────────────────
# TORCH TIMERS
# ─────────────────────────────────────────────────────────────────────────────

def time_with_torch(fn, device: str, warmup: int = 10, repeats: int = 100) -> float:
    """
    Time a function using CUDA events (most accurate GPU timing method).
    Returns median time in seconds.
    """
    import torch

    # Warmup runs — let GPU reach steady state
    for _ in range(warmup):
        fn()

    if device == "cuda":
        torch.cuda.synchronize()
        times = []
        for _ in range(repeats):
            start_evt = torch.cuda.Event(enable_timing=True)
            end_evt   = torch.cuda.Event(enable_timing=True)
            start_evt.record()
            fn()
            end_evt.record()
            torch.cuda.synchronize()
            times.append(start_evt.elapsed_time(end_evt) / 1000)  # ms → s
    else:
        # CPU / MPS timing
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)

    return float(np.median(times))


def time_with_numpy(fn, warmup: int = 5, repeats: int = 20) -> float:
    """
    CPU-only timing using numpy operations as proxy.
    Less accurate but works without PyTorch.
    """
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


# ─────────────────────────────────────────────────────────────────────────────
# OPERATOR BENCHMARKS
# ─────────────────────────────────────────────────────────────────────────────

class OperatorBenchmark:
    """
    Benchmarks each DL operator using real computation.
    PyTorch → CUDA if available, else NumPy CPU fallback.
    """

    def __init__(self, device: str = "cpu", dtype_str: str = "fp32"):
        self.device    = device
        self.dtype_str = dtype_str
        self.use_torch = False

        try:
            import torch
            self.torch = torch
            self.use_torch = True
            self.dtype = torch.float32 if dtype_str == "fp32" else torch.float16
        except ImportError:
            self.torch = None

    def _t(self, *shape) -> Any:
        """Create a random tensor on the target device."""
        if self.use_torch:
            return self.torch.randn(*shape, dtype=self.dtype, device=self.device)
        return np.random.randn(*shape).astype(np.float32)

    def benchmark_matmul(self, batch: int, m: int, n: int, k: int) -> float:
        if self.use_torch:
            A = self._t(batch, m, k)
            B = self._t(batch, k, n)
            return time_with_torch(lambda: self.torch.bmm(A, B), self.device)
        else:
            A = np.random.randn(batch, m, k).astype(np.float32)
            B = np.random.randn(batch, k, n).astype(np.float32)
            return time_with_numpy(lambda: np.matmul(A, B))

    def benchmark_conv2d(self, batch: int, ic: int, oc: int,
                          h: int, w: int, kh: int, kw: int) -> float:
        if self.use_torch:
            import torch.nn as nn
            x       = self._t(batch, ic, h, w)
            conv    = nn.Conv2d(ic, oc, (kh, kw), padding=kh//2,
                                bias=False).to(self.device).to(self.dtype)
            return time_with_torch(lambda: conv(x), self.device)
        else:
            # CPU fallback: simple matrix multiply proxy
            x = np.random.randn(batch, ic, h, w).astype(np.float32)
            w_np = np.random.randn(oc, ic, kh, kw).astype(np.float32)
            # Approximate with a matmul of equivalent size
            A = x.reshape(batch, ic, -1)
            B = w_np.reshape(oc, -1).T
            return time_with_numpy(lambda: np.matmul(A[:, :, 0], B))

    def benchmark_attention(self, batch: int, heads: int,
                             seq: int, dim: int) -> float:
        if self.use_torch:
            embed = heads * dim
            Q = self._t(batch, heads, seq, dim)
            K = self._t(batch, heads, seq, dim)
            V = self._t(batch, heads, seq, dim)
            scale = dim ** -0.5
            def attn_fn():
                scores = self.torch.matmul(Q, K.transpose(-2, -1)) * scale
                attn   = self.torch.softmax(scores, dim=-1)
                return self.torch.matmul(attn, V)
            return time_with_torch(attn_fn, self.device)
        else:
            Q = np.random.randn(batch * heads, seq, dim).astype(np.float32)
            K = np.random.randn(batch * heads, seq, dim).astype(np.float32)
            V = np.random.randn(batch * heads, seq, dim).astype(np.float32)
            def attn_np():
                scores = np.matmul(Q, K.transpose(0, 2, 1)) / (dim ** 0.5)
                e = np.exp(scores - scores.max(-1, keepdims=True))
                attn = e / e.sum(-1, keepdims=True)
                return np.matmul(attn, V)
            return time_with_numpy(attn_np)

    def benchmark_linear(self, batch: int, seq: int,
                          in_feat: int, out_feat: int) -> float:
        if self.use_torch:
            import torch.nn as nn
            x      = self._t(batch * seq, in_feat)
            linear = nn.Linear(in_feat, out_feat, bias=False).to(self.device).to(self.dtype)
            return time_with_torch(lambda: linear(x), self.device)
        else:
            x = np.random.randn(batch * seq, in_feat).astype(np.float32)
            W = np.random.randn(in_feat, out_feat).astype(np.float32)
            return time_with_numpy(lambda: np.dot(x, W))

    def benchmark_layer_norm(self, batch: int, seq: int, hidden: int) -> float:
        if self.use_torch:
            import torch.nn as nn
            x  = self._t(batch, seq, hidden)
            ln = nn.LayerNorm(hidden).to(self.device).to(self.dtype)
            return time_with_torch(lambda: ln(x), self.device)
        else:
            x = np.random.randn(batch, seq, hidden).astype(np.float32)
            def ln_np():
                mean = x.mean(-1, keepdims=True)
                std  = x.std(-1, keepdims=True) + 1e-5
                return (x - mean) / std
            return time_with_numpy(ln_np)

    def benchmark_embedding(self, vocab: int, batch: int,
                             seq: int, dim: int) -> float:
        if self.use_torch:
            import torch.nn as nn
            idx   = self.torch.randint(0, vocab, (batch, seq), device=self.device)
            emb   = nn.Embedding(vocab, dim).to(self.device).to(self.dtype)
            return time_with_torch(lambda: emb(idx), self.device)
        else:
            table = np.random.randn(vocab, dim).astype(np.float32)
            idx   = np.random.randint(0, vocab, (batch, seq))
            return time_with_numpy(lambda: table[idx])

    def run(self, op: str, cfg: Dict) -> float:
        """Dispatch to the right benchmark function."""
        dispatchers = {
            "matmul":          lambda: self.benchmark_matmul(
                                    cfg.get("batch",1), cfg.get("m",1024),
                                    cfg.get("n",1024),  cfg.get("k",1024)),
            "conv2d":          lambda: self.benchmark_conv2d(
                                    cfg.get("batch",1), cfg.get("ic",64),
                                    cfg.get("oc",64),   cfg.get("h",32),
                                    cfg.get("w",32),    cfg.get("kh",3),
                                    cfg.get("kw",3)),
            "attention":       lambda: self.benchmark_attention(
                                    cfg.get("batch",1), cfg.get("heads",8),
                                    cfg.get("seq",512), cfg.get("dim",64)),
            "linear":          lambda: self.benchmark_linear(
                                    cfg.get("batch",1), cfg.get("seq",1),
                                    cfg.get("in_feat",768), cfg.get("out_feat",3072)),
            "layer_norm":      lambda: self.benchmark_layer_norm(
                                    cfg.get("batch",1), cfg.get("seq",512),
                                    cfg.get("hidden",768)),
            "embedding":       lambda: self.benchmark_embedding(
                                    cfg.get("vocab",50257), cfg.get("batch",1),
                                    cfg.get("seq",512), cfg.get("dim",768)),
        }
        if op not in dispatchers:
            raise ValueError(f"No benchmark for op: {op}")
        return dispatchers[op]()


# ─────────────────────────────────────────────────────────────────────────────
# BENCHMARK SUITE
# ─────────────────────────────────────────────────────────────────────────────

# Standard configs to benchmark — covers common DL workloads
BENCHMARK_CONFIGS = [
    # MatMul — LLM feed-forward sizes
    ("matmul", {"batch": 1,  "m": 1024, "n": 1024, "k": 1024}),
    ("matmul", {"batch": 1,  "m": 2048, "n": 2048, "k": 2048}),
    ("matmul", {"batch": 1,  "m": 4096, "n": 4096, "k": 1024}),
    ("matmul", {"batch": 4,  "m": 512,  "n": 512,  "k": 512}),
    ("matmul", {"batch": 8,  "m": 256,  "n": 1024, "k": 256}),

    # Attention — BERT / GPT sizes
    ("attention", {"batch": 1,  "heads": 12, "seq": 128,  "dim": 64}),
    ("attention", {"batch": 1,  "heads": 12, "seq": 512,  "dim": 64}),
    ("attention", {"batch": 4,  "heads": 8,  "seq": 256,  "dim": 64}),
    ("attention", {"batch": 8,  "heads": 12, "seq": 512,  "dim": 64}),
    ("attention", {"batch": 1,  "heads": 16, "seq": 1024, "dim": 64}),

    # Linear — transformer FFN
    ("linear", {"batch": 1, "seq": 512,  "in_feat": 768,  "out_feat": 3072}),
    ("linear", {"batch": 1, "seq": 512,  "in_feat": 3072, "out_feat": 768}),
    ("linear", {"batch": 4, "seq": 128,  "in_feat": 1024, "out_feat": 4096}),
    ("linear", {"batch": 1, "seq": 1024, "in_feat": 768,  "out_feat": 768}),

    # Conv2D — ResNet layers
    ("conv2d", {"batch": 8,  "ic": 64,  "oc": 64,  "h": 56, "w": 56, "kh": 3, "kw": 3}),
    ("conv2d", {"batch": 8,  "ic": 128, "oc": 256, "h": 28, "w": 28, "kh": 3, "kw": 3}),
    ("conv2d", {"batch": 16, "ic": 256, "oc": 256, "h": 14, "w": 14, "kh": 3, "kw": 3}),
    ("conv2d", {"batch": 32, "ic": 256, "oc": 256, "h": 14, "w": 14, "kh": 1, "kw": 1}),

    # LayerNorm
    ("layer_norm", {"batch": 4, "seq": 512,  "hidden": 768}),
    ("layer_norm", {"batch": 1, "seq": 1024, "hidden": 1024}),

    # Embedding
    ("embedding", {"vocab": 50257, "batch": 1, "seq": 512, "dim": 768}),
    ("embedding", {"vocab": 32000, "batch": 4, "seq": 256, "dim": 512}),
]


def run_benchmark_suite(
    device: str = "cpu",
    dtype_str: str = "fp32",
    configs: List = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run all benchmarks and return a DataFrame with real timing results.
    """
    if configs is None:
        configs = BENCHMARK_CONFIGS

    bench  = OperatorBenchmark(device=device, dtype_str=dtype_str)
    rows   = []
    failed = 0

    print(f"\n  Running {len(configs)} benchmarks on {device.upper()} ({dtype_str})...")
    print(f"  {'Op':<20} {'Config':<45} {'Real Time':>12} {'Roofline':>12} {'Correction':>12}")
    print(f"  {'-'*20} {'-'*45} {'-'*12} {'-'*12} {'-'*12}")

    for op, cfg in configs:
        try:
            # Real timing
            real_time = bench.run(op, cfg)

            # Physics
            workload = compute_workload(op, cfg, dtype=dtype_str)

            # We need a hardware spec for roofline.
            # Use A100 as reference if no real GPU spec available.
            hw_id = "A100_80GB"   # will be replaced with real spec later
            hw      = GPU_PRESETS[hw_id]
            hw_feat = compute_hardware_features(hw)
            rl      = compute_roofline(workload, hw)

            correction = real_time / max(rl.t_roofline, 1e-15)

            def fmt(t):
                if t < 1e-6: return f"{t*1e6:.3f} μs"
                if t < 1e-3: return f"{t*1e3:.3f} ms"
                return f"{t:.4f} s"

            cfg_str = ", ".join(f"{k}={v}" for k, v in list(cfg.items())[:3])
            if verbose:
                print(f"  {op:<20} {cfg_str:<45} {fmt(real_time):>12} "
                      f"{fmt(rl.t_roofline):>12} {correction:>11.3f}x")

            rows.append({
                "op": op,
                "cfg": json.dumps(cfg),
                "dtype": dtype_str,
                "device": device,
                "real_time_s": real_time,
                "roofline_time_s": rl.t_roofline,
                "correction": correction,
                "is_memory_bound": rl.is_memory_bound,
                "arithmetic_intensity": workload.arithmetic_intensity,
                "total_flops": workload.total_flops,
                "total_bytes": workload.total_bytes,
                **{f"cfg_{k}": v for k, v in cfg.items()},
            })

        except Exception as e:
            failed += 1
            if verbose:
                print(f"  {op:<20} {'ERROR':<45} {str(e)[:40]}")

    df = pd.DataFrame(rows)
    print(f"\n  Completed: {len(rows)} succeeded, {failed} failed")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# REAL-DATA RETRAINING
# ─────────────────────────────────────────────────────────────────────────────

def build_real_features(row: pd.Series, hw: HardwareSpec) -> Optional[np.ndarray]:
    """Build feature vector from a real benchmark row."""
    try:
        cfg = json.loads(row["cfg"])
        wl  = compute_workload(row["op"], cfg, dtype=row.get("dtype", "fp32"))
        hwf = compute_hardware_features(hw)
        rl  = compute_roofline(wl, hw)
        return build_feature_vector(wl, hw, hwf, rl)
    except Exception:
        return None


def retrain_with_real_data(
    real_df: pd.DataFrame,
    hw: HardwareSpec,
    existing_model_path: str = "../models/dual_tower.pkl",
    output_model_path: str = "../models/dual_tower_real.pkl",
    synthetic_weight: float = 0.3,
    verbose: bool = True,
) -> Dict:
    """
    Retrain the DualTower model mixing real measurements with synthetic data.

    Strategy:
        - Real data: your actual GPU timings (high quality, small quantity)
        - Synthetic data: generated dataset (lower quality, large quantity)
        - Mix 70% real + 30% synthetic (real data weighted more)

    This is called "data augmentation" — real data anchors the model,
    synthetic data prevents overfitting to your specific GPU.
    """
    from dataset_generator import generate_dataset

    if verbose:
        print(f"\n  Building feature vectors from {len(real_df)} real measurements...")

    # Build real features
    real_X, real_y = [], []
    for _, row in real_df.iterrows():
        x = build_real_features(row, hw)
        if x is not None:
            real_X.append(x)
            real_y.append(float(row["correction"]))

    if len(real_X) == 0:
        raise ValueError("No valid real data rows — check benchmark output")

    real_X = np.array(real_X, dtype=np.float32)
    real_y = np.array(real_y, dtype=np.float32)

    if verbose:
        print(f"  Real data: {len(real_X)} samples")
        print(f"  Real correction range: {real_y.min():.2f}x – {real_y.max():.2f}x")

    # Generate synthetic data
    if verbose:
        print(f"\n  Generating synthetic augmentation data...")
    syn_X, syn_y, _ = generate_dataset(
        n_workloads=300, n_hardware=20, verbose=False
    )

    # Oversample real data to give it more weight
    # If real has 22 samples and synthetic has 6000,
    # repeat real ~13x so it's ~30% of total
    n_real   = len(real_X)
    n_syn    = len(syn_X)
    target_real_frac = 1.0 - synthetic_weight
    repeats  = max(1, int((target_real_frac * n_syn) / (n_real * synthetic_weight)))

    real_X_aug = np.tile(real_X, (repeats, 1))
    real_y_aug = np.tile(real_y, repeats)

    # Combine
    X_combined = np.vstack([real_X_aug, syn_X])
    y_combined = np.concatenate([real_y_aug, syn_y])

    if verbose:
        print(f"  Real samples (×{repeats}): {len(real_X_aug):,}")
        print(f"  Synthetic samples:         {len(syn_X):,}")
        print(f"  Total combined:            {len(X_combined):,}")
        print(f"\n  Training DualTower model on combined dataset...")

    # Train new model
    model = DualTowerModel(max_iter=500)
    model.fit(X_combined, y_combined, verbose=verbose)

    # Evaluate specifically on real data (most important metric)
    real_metrics = model.score(real_X, real_y)
    if verbose:
        print(f"\n  ── Real Data Accuracy ──────────────────────")
        print(f"  MAPE on real measurements: {real_metrics['mape_pct']:.2f}%")
        print(f"  Median error:              {real_metrics['median_pct_error']:.2f}%")
        print(f"  Within 10%:                {real_metrics['within_10pct']:.1f}%")
        print(f"  R²:                        {real_metrics['r2']:.4f}")

    # Save
    Path(output_model_path).parent.mkdir(exist_ok=True)
    with open(output_model_path, "wb") as f:
        pickle.dump(model, f)
    if verbose:
        print(f"\n  ✓ Saved real-data model to: {output_model_path}")

    return {
        "real_samples": n_real,
        "combined_samples": len(X_combined),
        "real_mape_pct": real_metrics["mape_pct"],
        "real_r2": real_metrics["r2"],
        "model_path": output_model_path,
    }


# ─────────────────────────────────────────────────────────────────────────────
# COMPARISON: SYNTHETIC vs REAL
# ─────────────────────────────────────────────────────────────────────────────

def compare_models(
    real_df: pd.DataFrame,
    hw: HardwareSpec,
    synthetic_model_path: str = "../models/dual_tower.pkl",
    real_model_path: str = "../models/dual_tower_real.pkl",
) -> pd.DataFrame:
    """
    Compare synthetic-trained vs real-data-trained model on real measurements.
    Shows how much real data improves accuracy.
    """
    # Build features
    Xs, ys = [], []
    for _, row in real_df.iterrows():
        x = build_real_features(row, hw)
        if x is not None:
            Xs.append(x)
            ys.append(float(row["correction"]))

    X = np.array(Xs, dtype=np.float32)
    y = np.array(ys, dtype=np.float32)

    rows = []
    for name, path in [("Synthetic Model", synthetic_model_path),
                        ("Real-Data Model", real_model_path)]:
        if not Path(path).exists():
            continue
        with open(path, "rb") as f:
            model = pickle.load(f)
        m = model.score(X, y)
        rows.append({
            "Model": name,
            "MAPE (%)": m["mape_pct"],
            "Median Err (%)": m["median_pct_error"],
            "Within 10% (%)": m["within_10pct"],
            "R²": m["r2"],
        })

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────────────────────────
# API ENDPOINT INTEGRATION
# ─────────────────────────────────────────────────────────────────────────────

def register_real_timer_routes(app, framework):
    """
    Add real-timer endpoints to the existing Flask app.
    Call this from server.py after creating the app.
    """
    from flask import request, jsonify

    @app.route("/benchmark", methods=["POST"])
    def benchmark_endpoint():
        """
        Run real hardware benchmarks on this machine's GPU/CPU.

        Body (optional):
            ops: list of op names to benchmark ["matmul", "attention", ...]
            dtype: "fp32" | "fp16" [fp32]
            save: bool — save results to CSV [false]

        Returns real execution times + comparison vs roofline.
        """
        body     = request.get_json(force=True) or {}
        dtype    = body.get("dtype", "fp32")
        save     = body.get("save", False)
        ops_filter = body.get("ops", None)

        hw_info = detect_hardware()
        device  = hw_info["device"]

        configs = BENCHMARK_CONFIGS
        if ops_filter:
            configs = [(op, cfg) for op, cfg in configs if op in ops_filter]

        df = run_benchmark_suite(device=device, dtype_str=dtype,
                                  configs=configs, verbose=False)

        if save and len(df) > 0:
            path = Path(__file__).parent.parent / "real_timings.csv"
            df.to_csv(path, index=False)

        results = []
        for _, row in df.iterrows():
            results.append({
                "op": row["op"],
                "real_time_fmt": _fmt(row["real_time_s"]),
                "roofline_time_fmt": _fmt(row["roofline_time_s"]),
                "correction": round(float(row["correction"]), 4),
                "bound_type": "MEMORY" if row["is_memory_bound"] else "COMPUTE",
                "arithmetic_intensity": round(float(row["arithmetic_intensity"]), 2),
            })

        return jsonify({"status": "ok", "data": {
            "device": device,
            "gpu_name": hw_info.get("gpu_name", "CPU"),
            "n_benchmarks": len(results),
            "results": results,
        }})

    @app.route("/benchmark/retrain", methods=["POST"])
    def retrain_endpoint():
        """
        Retrain the model using real measurements from this machine.

        Body (optional):
            dtype: "fp32" | "fp16" [fp32]
            synthetic_weight: float 0-1 [0.3]

        Steps:
            1. Runs full benchmark suite on this machine
            2. Retrains DualTower mixing real + synthetic data
            3. Replaces the active model with the retrained version
        """
        body   = request.get_json(force=True) or {}
        dtype  = body.get("dtype", "fp32")
        sw     = float(body.get("synthetic_weight", 0.3))

        if not framework.is_trained:
            return jsonify({"status": "error",
                            "message": "Train the base model first via POST /train"}), 400

        hw_info = detect_hardware()
        hw_spec = get_gpu_spec_from_device(hw_info) or GPU_PRESETS["A100_80GB"]
        device  = hw_info["device"]

        # Run benchmarks
        df = run_benchmark_suite(device=device, dtype_str=dtype, verbose=False)
        if len(df) == 0:
            return jsonify({"status": "error", "message": "No benchmarks succeeded"}), 500

        # Retrain
        result = retrain_with_real_data(
            df, hw_spec,
            existing_model_path=str(Path(framework.model_dir) / "dual_tower.pkl"),
            output_model_path=str(Path(framework.model_dir) / "dual_tower_real.pkl"),
            synthetic_weight=sw,
            verbose=False,
        )

        # Hot-swap the model in the running framework
        real_model_path = Path(framework.model_dir) / "dual_tower_real.pkl"
        if real_model_path.exists():
            import pickle
            from predictor import HybridPredictor
            with open(real_model_path, "rb") as f:
                new_model = pickle.load(f)
            framework.predictor.model = new_model
            framework.predictor.model_name = "dual_tower_real"

        return jsonify({"status": "ok", "data": {
            **result,
            "message": "Model retrained with real hardware measurements and hot-swapped.",
            "device": device,
            "gpu": hw_info.get("gpu_name", "CPU"),
        }})

    return app


def _fmt(t: float) -> str:
    if t < 1e-6: return f"{t*1e6:.3f} μs"
    if t < 1e-3: return f"{t*1e3:.3f} ms"
    return f"{t:.4f} s"


# ─────────────────────────────────────────────────────────────────────────────
# MAIN — run directly
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GPU Performance Oracle — Real Timer")
    parser.add_argument("--ops",   nargs="+", default=None,
                        help="Ops to benchmark (default: all)")
    parser.add_argument("--dtype", default="fp32", choices=["fp32", "fp16"],
                        help="Data type")
    parser.add_argument("--save",  action="store_true",
                        help="Save results to real_timings.csv")
    parser.add_argument("--retrain", action="store_true",
                        help="Retrain model after benchmarking")
    args = parser.parse_args()

    print("\n" + "="*60)
    print("  GPU Performance Oracle — Real Hardware Timer")
    print("="*60)

    # Detect hardware
    print("\n▸ Detecting hardware...")
    hw_info = detect_hardware()
    device  = hw_info["device"]
    hw_spec = get_gpu_spec_from_device(hw_info) or GPU_PRESETS["A100_80GB"]

    print(f"\n  Using spec: {hw_spec.name}")
    print(f"  FP32: {hw_spec.fp32_tflops} TFLOPs | BW: {hw_spec.mem_bw} GB/s | SMs: {hw_spec.sm_count}")

    # Filter configs
    configs = BENCHMARK_CONFIGS
    if args.ops:
        configs = [(op, cfg) for op, cfg in configs if op in args.ops]
        print(f"\n  Filtering to ops: {args.ops} → {len(configs)} configs")

    # Run benchmarks
    print(f"\n▸ Running benchmarks...")
    df = run_benchmark_suite(
        device=device,
        dtype_str=args.dtype,
        configs=configs,
        verbose=True,
    )

    if len(df) == 0:
        print("\n✗ No benchmarks succeeded. Check your environment.")
        sys.exit(1)

    # Summary
    print(f"\n▸ Summary:")
    print(f"  Avg correction factor: {df['correction'].mean():.3f}x")
    print(f"  Min correction: {df['correction'].min():.3f}x  ({df.loc[df['correction'].idxmin(), 'op']})")
    print(f"  Max correction: {df['correction'].max():.3f}x  ({df.loc[df['correction'].idxmax(), 'op']})")
    print(f"  Memory-bound ops: {df['is_memory_bound'].sum()} / {len(df)}")

    # Save
    if args.save:
        out = Path(__file__).parent.parent / "real_timings.csv"
        df.to_csv(out, index=False)
        print(f"\n  ✓ Saved to: {out}")

    # Retrain
    if args.retrain:
        print(f"\n▸ Retraining model with real data...")
        model_dir = Path(__file__).parent.parent / "models"
        if not (model_dir / "dual_tower.pkl").exists():
            print("  ✗ No base model found. Run 'python server.py' and POST /train first.")
        else:
            result = retrain_with_real_data(
                df, hw_spec,
                existing_model_path=str(model_dir / "dual_tower.pkl"),
                output_model_path=str(model_dir / "dual_tower_real.pkl"),
                verbose=True,
            )
            print(f"\n  ✓ Retrained model MAPE: {result['real_mape_pct']:.2f}%")

            # Compare
            print(f"\n▸ Comparing models on real data:")
            comp = compare_models(df, hw_spec,
                                  str(model_dir / "dual_tower.pkl"),
                                  str(model_dir / "dual_tower_real.pkl"))
            print(comp.to_string(index=False))

    print(f"\n{'='*60}")
    print(f"  Done!")
    print(f"{'='*60}\n")