"""
Phase 2: Synthetic Dataset Generator
=====================================
Generates a large synthetic dataset of (workload, hardware) → correction_factor pairs.

The "true" execution time is modeled as:
    true_time = roofline_time × correction_factor

Where correction_factor captures real micro-architecture effects:
  1. Cache efficiency      — depends on AI ratio and L2 pressure
  2. Memory stall penalty  — memory-bound kernels pay extra latency
  3. SM occupancy factor   — partial warp fills, register pressure
  4. Kernel launch overhead— fixed cost amortized over compute time
  5. Warp divergence       — branch-heavy ops pay extra
  6. Tile quantization     — compute doesn't perfectly tile onto SMs
  7. Vendor overhead       — AMD/Intel runtime stack vs CUDA

Dataset size: ~50,000 pairs (1000 workload × 50 hw variants)
"""

import math
import random
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional
from dataclasses import asdict

from physics_engine import (
    WorkloadMetrics, HardwareSpec, HardwareFeatures, RooflineResult,
    compute_workload, compute_hardware_features, compute_roofline,
    GPU_PRESETS, DTYPE_BYTES,
)

# ─────────────────────────────────────────────────────────────────────────────
# MICRO-ARCHITECTURE INEFFICIENCY MODEL
# ─────────────────────────────────────────────────────────────────────────────

def compute_true_correction(
    workload: WorkloadMetrics,
    hw: HardwareSpec,
    hw_feats: HardwareFeatures,
    roofline: RooflineResult,
    noise_scale: float = 0.03,
    seed: Optional[int] = None,
) -> float:
    """
    Physics-grounded correction factor model.

    Returns: correction ≥ 1.0  (roofline is a lower bound)

    Each term is multiplicative and modeled from known GPU micro-architecture
    inefficiency sources described in the GPU performance literature.
    """
    rng = np.random.default_rng(seed)

    ai = workload.arithmetic_intensity
    ridge = hw_feats.flops_to_bw_ratio
    ai_ratio = ai / max(ridge, 0.001)    # 1.0 = exactly at ridge point

    # ── 1. Cache miss penalty ────────────────────────────────────────────────
    # Memory-bound kernels suffer more from cache misses.
    # L2 pressure: lower l2_cache / mem_bw → more DRAM traffic.
    cache_miss_factor = 0.35 / (1.0 + hw_feats.cache_pressure_est * max(ai_ratio, 0.05))
    cache_correction = 1.0 + cache_miss_factor

    # ── 2. Memory stall penalty ──────────────────────────────────────────────
    # Memory-bound kernels wait on DRAM latency (hundreds of cycles).
    # Effect is strongest when AI << ridge_point.
    if ai_ratio < 1.0:
        # Severity grows as workload becomes more memory-bound
        stall_depth = (1.0 - ai_ratio) ** 1.2
        mem_latency_cycles = 400   # ~400 cycle HBM latency
        clock_hz = hw.clock_speed * 1e9
        # Stall fraction: fraction of time warps are stalled
        stall_fraction = stall_depth * 0.3
        mem_correction = 1.0 + stall_fraction * (mem_latency_cycles / (clock_hz * roofline.t_roofline + 1e-12))
        mem_correction = min(max(mem_correction, 1.0), 2.0)
    else:
        mem_correction = 1.0 + 0.02 * (1.0 / ai_ratio)  # tiny stall even for compute-bound

    # ── 3. SM occupancy (warp scheduling efficiency) ─────────────────────────
    # Small tiles or register-heavy kernels → lower occupancy.
    # Larger SM count makes it harder to keep all SMs busy for small batches.
    waves = (workload.batch_size * workload.param_count) / max(hw.sm_count * 256, 1)
    occupancy_penalty = 0.0
    if waves < 4.0:
        occupancy_penalty = 0.08 * (1.0 - min(waves / 4.0, 1.0))
    sm_correction = 1.0 + occupancy_penalty

    # ── 4. Kernel launch overhead ────────────────────────────────────────────
    # Fixed ~5-10 μs per kernel launch on modern GPUs.
    # Dominates for tiny kernels (small models, small batches).
    launch_overhead_s = 6e-6   # 6 μs typical CUDA kernel launch
    launch_correction = 1.0 + launch_overhead_s / max(roofline.t_roofline, 1e-12)
    launch_correction = min(launch_correction, 3.0)  # cap: can't dominate indefinitely

    # ── 5. Warp divergence ───────────────────────────────────────────────────
    # Ops with irregular access patterns (attention softmax, activation functions)
    # incur branch penalties. Approximated from op type.
    divergence_map = {
        "attention": 0.07,   # softmax, masking
        "conv2d": 0.03,
        "matmul": 0.01,      # very regular
        "linear": 0.02,
        "layer_norm": 0.05,  # reduction ops
        "depthwise_conv2d": 0.04,
        "embedding": 0.12,   # very irregular memory access
    }
    div_factor = divergence_map.get(workload.op_type, 0.04)
    divergence_correction = 1.0 + div_factor

    # ── 6. Tile quantization loss ─────────────────────────────────────────────
    # GPU kernels operate in fixed tile sizes (e.g., 128×128 for matmul).
    # When tensor dimensions aren't multiples of tile size, last tiles are wasteful.
    typical_tile = 128
    dim_estimate = math.sqrt(max(workload.total_flops / max(workload.batch_size, 1), 1.0))
    quant_loss = (typical_tile - (dim_estimate % typical_tile)) / typical_tile
    quant_loss = max(quant_loss, 0.0) * 0.15   # up to 15% waste
    tile_correction = 1.0 + quant_loss * (0.5 + 0.5 * (1.0 - min(ai_ratio, 1.0)))

    # ── 7. Vendor/runtime overhead ────────────────────────────────────────────
    # CUDA is most optimized; ROCm and OneAPI have extra overhead.
    vendor_overhead = {"NVIDIA": 0.0, "AMD": 0.035, "Intel": 0.06, "Custom": 0.04}
    vendor_correction = 1.0 + vendor_overhead.get(hw.vendor, 0.04)

    # ── Combine all corrections (multiplicative) ──────────────────────────────
    total_correction = (
        cache_correction *
        mem_correction *
        sm_correction *
        launch_correction *
        divergence_correction *
        tile_correction *
        vendor_correction
    )

    # ── Inject realistic noise ────────────────────────────────────────────────
    # Real GPU measurements have 2-5% variability from thermal throttling,
    # OS scheduling jitter, memory controller contention.
    noise = 1.0 + rng.normal(0, noise_scale)
    noise = max(0.85, min(noise, 1.20))  # clip to ±20%

    return float(max(total_correction * noise, 1.001))


# ─────────────────────────────────────────────────────────────────────────────
# WORKLOAD SAMPLING
# ─────────────────────────────────────────────────────────────────────────────

def sample_workload_configs(n: int = 1000, seed: int = 42) -> List[Tuple[str, Dict]]:
    """
    Sample n random (op_type, cfg) pairs covering diverse DL workloads.
    """
    rng = random.Random(seed)
    configs = []

    for i in range(n):
        op = rng.choice(["conv2d", "matmul", "attention", "linear",
                          "depthwise_conv2d", "layer_norm"])
        dtype = rng.choice(["fp32", "fp16", "fp32", "fp32"])   # fp32 skewed

        if op == "conv2d":
            batch  = rng.choice([1, 2, 4, 8, 16, 32, 64])
            ic     = rng.choice([3, 16, 32, 64, 128, 256, 512])
            oc     = rng.choice([16, 32, 64, 128, 256, 512])
            hw_sz  = rng.choice([7, 14, 28, 56, 112, 224])
            ksize  = rng.choice([1, 3, 5])
            cfg = {"batch": batch, "ic": ic, "oc": oc, "h": hw_sz, "w": hw_sz,
                   "kh": ksize, "kw": ksize, "stride": 1, "padding": ksize // 2}

        elif op == "matmul":
            batch = rng.choice([1, 2, 4, 8, 16])
            dim   = rng.choice([256, 512, 1024, 2048, 4096])
            n_dim = rng.choice([256, 512, 1024, 2048, 4096])
            k_dim = rng.choice([256, 512, 1024, 2048, 4096])
            cfg = {"batch": batch, "m": dim, "n": n_dim, "k": k_dim}

        elif op == "attention":
            batch = rng.choice([1, 2, 4, 8, 16, 32])
            heads = rng.choice([4, 8, 12, 16, 32])
            seq   = rng.choice([64, 128, 256, 512, 1024, 2048])
            dim   = rng.choice([32, 64, 128])
            cfg = {"batch": batch, "heads": heads, "seq": seq, "dim": dim}

        elif op == "linear":
            batch   = rng.choice([1, 4, 8, 16, 32, 64])
            seq     = rng.choice([1, 32, 128, 512])
            in_feat = rng.choice([256, 512, 768, 1024, 2048, 4096])
            out_feat = rng.choice([256, 512, 768, 1024, 2048, 4096])
            cfg = {"batch": batch, "seq": seq, "in_feat": in_feat, "out_feat": out_feat}

        elif op == "depthwise_conv2d":
            batch    = rng.choice([1, 4, 8, 16, 32])
            channels = rng.choice([32, 64, 128, 256, 512])
            hw_sz    = rng.choice([14, 28, 56, 112])
            ksize    = rng.choice([3, 5])
            cfg = {"batch": batch, "channels": channels, "h": hw_sz, "w": hw_sz,
                   "kh": ksize, "kw": ksize}

        else:  # layer_norm
            batch  = rng.choice([1, 4, 8, 16, 32])
            seq    = rng.choice([64, 128, 256, 512, 1024])
            hidden = rng.choice([256, 512, 768, 1024, 2048])
            cfg = {"batch": batch, "seq": seq, "hidden": hidden}

        cfg["dtype"] = dtype
        configs.append((op, cfg))

    return configs


def sample_hardware_variants(n: int = 50, seed: int = 42) -> List[HardwareSpec]:
    """
    Sample n hardware specs — uses all presets + synthetic variants.
    """
    rng = random.Random(seed)
    hw_list = list(GPU_PRESETS.values())

    # Add synthetic GPU variants
    n_synthetic = max(0, n - len(hw_list))
    for i in range(n_synthetic):
        base = rng.choice(hw_list[:len(GPU_PRESETS)])
        scale_flops = rng.uniform(0.5, 2.5)
        scale_bw    = rng.uniform(0.5, 2.5)
        scale_sms   = rng.uniform(0.4, 2.0)
        vendor = rng.choice(["NVIDIA", "AMD", "Intel"])
        hw_list.append(HardwareSpec(
            name=f"Synthetic_{i:04d}",
            vendor=vendor,
            fp32_tflops=round(base.fp32_tflops * scale_flops, 2),
            mem_bw=round(base.mem_bw * scale_bw, 1),
            sm_count=int(base.sm_count * scale_sms),
            l2_cache=round(base.l2_cache * rng.uniform(0.5, 3.0), 1),
            clock_speed=round(base.clock_speed * rng.uniform(0.8, 1.3), 2),
        ))

    return hw_list[:n]


# ─────────────────────────────────────────────────────────────────────────────
# FEATURE VECTOR BUILDER
# ─────────────────────────────────────────────────────────────────────────────

# Workload feature names (for interpretability)
WORKLOAD_FEATURE_NAMES = [
    "log_total_flops",
    "log_total_bytes",
    "arithmetic_intensity",
    "log_arithmetic_intensity",
    "log_batch_size",
    "log_param_count",
    "dtype_bytes",
    # One-hot op type
    "is_conv2d", "is_matmul", "is_attention", "is_linear",
    "is_depthwise_conv2d", "is_layer_norm", "is_embedding",
]

HARDWARE_FEATURE_NAMES = [
    "log_compute_per_sm",
    "log_mem_bw_per_sm",
    "log_flops_to_bw_ratio",
    "log_cache_pressure",
    "log_sm_count",
    "log_l2_per_sm",
    "clock_normalized",
    "log_fp32_tflops",
    "log_mem_bw",
]

INTERACTION_FEATURE_NAMES = [
    "ai_over_ridge",          # AI / ridge_point
    "ai_distance_ridge",      # |AI - ridge| normalized
    "compute_utilization",    # roofline compute util
    "memory_utilization",     # roofline memory util
    "is_memory_bound",
    "waves_per_sm",           # batch × params / sm_count — occupancy proxy
    "roofline_time_log",
]

ALL_FEATURE_NAMES = WORKLOAD_FEATURE_NAMES + HARDWARE_FEATURE_NAMES + INTERACTION_FEATURE_NAMES

OP_TYPES = ["conv2d", "matmul", "attention", "linear", "depthwise_conv2d", "layer_norm", "embedding"]


def build_feature_vector(
    workload: WorkloadMetrics,
    hw: HardwareSpec,
    hw_feats: HardwareFeatures,
    roofline: RooflineResult,
) -> np.ndarray:
    """
    Build a fixed-length feature vector for the DL correction model.
    All values are log-transformed where appropriate for numerical stability.
    """
    safe_log = lambda x: math.log(max(abs(x), 1e-12))

    # ── Workload features ─────────────────────────────────────────────────────
    op_onehot = [float(workload.op_type == op) for op in OP_TYPES]
    workload_feats = [
        safe_log(workload.total_flops),
        safe_log(workload.total_bytes),
        workload.arithmetic_intensity,
        safe_log(workload.arithmetic_intensity),
        safe_log(workload.batch_size),
        safe_log(max(workload.param_count, 1)),
        float(workload.dtype_bytes),
    ] + op_onehot

    # ── Hardware features ─────────────────────────────────────────────────────
    hardware_feats = [
        safe_log(hw_feats.compute_per_sm),
        safe_log(max(hw_feats.mem_bw_per_sm, 1e-6)),
        safe_log(hw_feats.flops_to_bw_ratio),
        safe_log(max(hw_feats.cache_pressure_est, 1e-6)),
        safe_log(hw_feats.sm_count),
        safe_log(max(hw_feats.l2_per_sm, 1e-6)),
        hw_feats.clock_normalized,
        safe_log(hw.fp32_tflops),
        safe_log(hw.mem_bw),
    ]

    # ── Interaction features ──────────────────────────────────────────────────
    ai_over_ridge = workload.arithmetic_intensity / max(hw_feats.flops_to_bw_ratio, 1e-6)
    ai_dist_ridge = abs(workload.arithmetic_intensity - hw_feats.flops_to_bw_ratio) \
                    / max(hw_feats.flops_to_bw_ratio, 1e-6)
    waves = (workload.batch_size * max(workload.param_count, 1)) / max(hw.sm_count, 1)

    interaction_feats = [
        ai_over_ridge,
        ai_dist_ridge,
        roofline.utilization_compute,
        roofline.utilization_memory,
        float(roofline.is_memory_bound),
        safe_log(max(waves, 1e-6)),
        safe_log(max(roofline.t_roofline, 1e-12)),
    ]

    return np.array(workload_feats + hardware_feats + interaction_feats, dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# DATASET GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def generate_dataset(
    n_workloads: int = 1000,
    n_hardware: int = 50,
    noise_scale: float = 0.03,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """
    Generate the full synthetic training dataset.

    Returns:
        X: feature matrix  (N × n_features)
        y: correction targets  (N,)
        meta_df: metadata DataFrame for analysis
    """
    rng = random.Random(seed)
    workload_configs = sample_workload_configs(n_workloads, seed=seed)
    hw_list          = sample_hardware_variants(n_hardware, seed=seed + 1)

    rows_X    = []
    rows_y    = []
    meta_rows = []

    total = len(workload_configs) * len(hw_list)
    count = 0

    for w_idx, (op, cfg) in enumerate(workload_configs):
        dtype = cfg.pop("dtype", "fp32")

        try:
            workload = compute_workload(op, cfg, dtype=dtype)
        except Exception as e:
            if verbose:
                print(f"  [WARN] Skipping workload {op} {cfg}: {e}")
            continue

        for h_idx, hw in enumerate(hw_list):
            count += 1
            try:
                hw_feats = compute_hardware_features(hw)
                roofline = compute_roofline(workload, hw)

                # Skip degenerate cases
                if roofline.t_roofline < 1e-15:
                    continue

                correction = compute_true_correction(
                    workload, hw, hw_feats, roofline,
                    noise_scale=noise_scale,
                    seed=seed + w_idx * 1000 + h_idx,
                )

                feat_vec = build_feature_vector(workload, hw, hw_feats, roofline)

                rows_X.append(feat_vec)
                rows_y.append(correction)
                meta_rows.append({
                    "op_type": op,
                    "gpu_name": hw.name,
                    "vendor": hw.vendor,
                    "dtype": dtype,
                    "total_flops": workload.total_flops,
                    "total_bytes": workload.total_bytes,
                    "arithmetic_intensity": workload.arithmetic_intensity,
                    "is_memory_bound": roofline.is_memory_bound,
                    "t_roofline_s": roofline.t_roofline,
                    "correction": correction,
                    "true_time_s": roofline.t_roofline * correction,
                })

            except Exception as e:
                if verbose:
                    print(f"  [WARN] Skipping pair ({op}, {hw.name}): {e}")

        if verbose and w_idx % 200 == 0:
            print(f"  Generated {len(rows_X):,} samples ({w_idx}/{len(workload_configs)} workloads)...")

        cfg["dtype"] = dtype  # restore

    X = np.vstack(rows_X).astype(np.float32)
    y = np.array(rows_y, dtype=np.float32)
    meta_df = pd.DataFrame(meta_rows)

    if verbose:
        print(f"\n✓ Dataset: {X.shape[0]:,} samples, {X.shape[1]} features")
        print(f"  Correction factor: min={y.min():.3f}, max={y.max():.3f}, "
              f"mean={y.mean():.3f}, std={y.std():.3f}")

    return X, y, meta_df


if __name__ == "__main__":
    print("Generating synthetic dataset...")
    X, y, meta = generate_dataset(n_workloads=500, n_hardware=30, verbose=True)
    print(f"\nOp type distribution:\n{meta['op_type'].value_counts()}")
    print(f"\nVendor distribution:\n{meta['vendor'].value_counts()}")
    print(f"\nBound type: {meta['is_memory_bound'].mean():.1%} memory bound")
