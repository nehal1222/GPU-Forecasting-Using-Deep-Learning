"""
Phase 1: Physics Engine
=======================
Computes workload FLOPs, bytes moved, arithmetic intensity,
hardware-derived features, and roofline bounds.

All physics formulas are derived from first principles:
  - FLOPs: standard multiply-accumulate counts
  - Bytes: input + weight + output tensors × dtype size
  - Roofline: T = max(FLOPs / peak_TFLOPS, Bytes / peak_BW)
"""

import math
from dataclasses import dataclass, field
from typing import Dict, Any, Optional

# ─────────────────────────────────────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class WorkloadMetrics:
    total_flops: float          # raw floating point operations
    total_bytes: float          # bytes transferred (DRAM)
    arithmetic_intensity: float # FLOPs / Byte
    batch_size: int
    param_count: int
    op_type: str
    dtype_bytes: int = 4        # FP32 default

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_flops": self.total_flops,
            "total_bytes": self.total_bytes,
            "arithmetic_intensity": self.arithmetic_intensity,
            "batch_size": self.batch_size,
            "param_count": self.param_count,
            "op_type": self.op_type,
            "dtype_bytes": self.dtype_bytes,
            "flops_giga": self.total_flops / 1e9,
            "bytes_mega": self.total_bytes / 1e6,
        }


@dataclass
class HardwareSpec:
    name: str
    vendor: str                 # NVIDIA | AMD | Intel | Custom
    fp32_tflops: float          # peak FP32 throughput in TFLOPs
    mem_bw: float               # peak memory bandwidth in GB/s
    sm_count: int               # streaming multiprocessors / CUs
    l2_cache: float             # L2 cache in MB
    clock_speed: float          # base clock in GHz
    fp16_tflops: Optional[float] = None  # tensor core throughput
    has_tensor_cores: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "vendor": self.vendor,
            "fp32_tflops": self.fp32_tflops,
            "mem_bw": self.mem_bw,
            "sm_count": self.sm_count,
            "l2_cache": self.l2_cache,
            "clock_speed": self.clock_speed,
        }


@dataclass
class HardwareFeatures:
    compute_per_sm: float       # TFLOPs per SM
    mem_bw_per_sm: float        # GB/s per SM
    flops_to_bw_ratio: float    # ridge point in FLOPs/Byte
    cache_pressure_est: float   # L2 cache / mem_bw proxy
    sm_count: int
    l2_per_sm: float
    clock_normalized: float     # clock / max_known_clock

    def to_list(self) -> list:
        return [
            self.compute_per_sm,
            self.mem_bw_per_sm,
            self.flops_to_bw_ratio,
            self.cache_pressure_est,
            self.sm_count,
            self.l2_per_sm,
            self.clock_normalized,
        ]


@dataclass
class RooflineResult:
    t_compute: float            # FLOPs / peak_compute (seconds)
    t_memory: float             # Bytes / peak_bw (seconds)
    t_roofline: float           # max(t_compute, t_memory)
    ridge_point: float          # FLOPs/Byte at crossover
    is_memory_bound: bool
    utilization_compute: float  # t_roofline / t_compute  (≤ 1)
    utilization_memory: float   # t_roofline / t_memory   (≤ 1)

    def to_dict(self) -> Dict[str, Any]:
        def fmt(t):
            if t < 1e-9:   return f"{t*1e12:.3f} ps"
            if t < 1e-6:   return f"{t*1e9:.3f} ns"
            if t < 1e-3:   return f"{t*1e6:.3f} μs"
            if t < 1.0:    return f"{t*1e3:.3f} ms"
            return f"{t:.3f} s"
        return {
            "t_compute_s": self.t_compute,
            "t_memory_s": self.t_memory,
            "t_roofline_s": self.t_roofline,
            "t_compute_fmt": fmt(self.t_compute),
            "t_memory_fmt": fmt(self.t_memory),
            "t_roofline_fmt": fmt(self.t_roofline),
            "ridge_point": self.ridge_point,
            "is_memory_bound": self.is_memory_bound,
            "bound_type": "MEMORY" if self.is_memory_bound else "COMPUTE",
            "utilization_compute": self.utilization_compute,
            "utilization_memory": self.utilization_memory,
        }


# ─────────────────────────────────────────────────────────────────────────────
# OPERATOR FLOP / BYTE MODELS
# ─────────────────────────────────────────────────────────────────────────────

class OperatorModel:
    """
    FLOPs and memory-access counts for common DL operators.
    All counts assume FP32 (4 bytes). Multiply by dtype factor for other types.
    """

    @staticmethod
    def conv2d(batch: int, ic: int, oc: int, h: int, w: int,
               kh: int, kw: int, stride: int = 1, padding: int = 0,
               groups: int = 1, dtype_bytes: int = 4) -> tuple[float, float]:
        """
        Standard 2D convolution.
        FLOPs = 2 × B × OC × OH × OW × (IC/G) × KH × KW
        (2 for multiply-accumulate)
        """
        oh = (h + 2 * padding - kh) // stride + 1
        ow = (w + 2 * padding - kw) // stride + 1
        ic_per_group = ic // groups
        flops = float(2 * batch * oc * oh * ow * ic_per_group * kh * kw)
        # Bytes: input + weights + output (no bias for simplicity)
        bytes_in    = batch * ic * h * w * dtype_bytes
        bytes_wt    = oc * ic_per_group * kh * kw * dtype_bytes
        bytes_out   = batch * oc * oh * ow * dtype_bytes
        total_bytes = float(bytes_in + bytes_wt + bytes_out)
        return flops, total_bytes

    @staticmethod
    def matmul(batch: int, m: int, n: int, k: int,
               dtype_bytes: int = 4) -> tuple[float, float]:
        """
        Batched matrix multiplication: (B, M, K) × (B, K, N) → (B, M, N)
        FLOPs = 2 × B × M × N × K
        """
        flops = float(2 * batch * m * n * k)
        bytes_a  = batch * m * k * dtype_bytes
        bytes_b  = batch * k * n * dtype_bytes
        bytes_c  = batch * m * n * dtype_bytes
        total_bytes = float(bytes_a + bytes_b + bytes_c)
        return flops, total_bytes

    @staticmethod
    def attention(batch: int, heads: int, seq: int, dim: int,
                  dtype_bytes: int = 4) -> tuple[float, float]:
        """
        Multi-head self-attention.
        FLOPs: QK^T + softmax + AV + output projection
          QK^T:  2 × B × H × S × S × D
          AV:    2 × B × H × S × D × S
          QKV proj: 3 × 2 × B × S × (H×D) × (H×D)
          Out proj:     2 × B × S × (H×D) × (H×D)
        """
        embed = heads * dim
        qk_flops   = 2 * batch * heads * seq * seq * dim
        av_flops   = 2 * batch * heads * seq * dim * seq
        qkv_flops  = 3 * 2 * batch * seq * embed * embed
        out_flops  =     2 * batch * seq * embed * embed
        flops = float(qk_flops + av_flops + qkv_flops + out_flops)

        # Bytes: Q, K, V tensors + attention matrix + output
        qkv_bytes  = 3 * batch * heads * seq * dim * dtype_bytes
        attn_bytes = batch * heads * seq * seq * dtype_bytes
        out_bytes  = batch * seq * embed * dtype_bytes
        wqkv_bytes = 3 * embed * embed * dtype_bytes
        wo_bytes   = embed * embed * dtype_bytes
        total_bytes = float(qkv_bytes + attn_bytes + out_bytes + wqkv_bytes + wo_bytes)
        return flops, total_bytes

    @staticmethod
    def linear(batch: int, seq: int, in_feat: int, out_feat: int,
               dtype_bytes: int = 4) -> tuple[float, float]:
        """
        Feed-forward / fully-connected layer.
        """
        flops = float(2 * batch * seq * in_feat * out_feat)
        bytes_x = batch * seq * in_feat * dtype_bytes
        bytes_w = in_feat * out_feat * dtype_bytes
        bytes_y = batch * seq * out_feat * dtype_bytes
        total_bytes = float(bytes_x + bytes_w + bytes_y)
        return flops, total_bytes

    @staticmethod
    def depthwise_conv2d(batch: int, channels: int, h: int, w: int,
                         kh: int, kw: int, dtype_bytes: int = 4) -> tuple[float, float]:
        """
        Depthwise separable conv (MobileNet-style).
        FLOPs = 2 × B × C × H × W × KH × KW
        """
        flops = float(2 * batch * channels * h * w * kh * kw)
        bytes_in  = batch * channels * h * w * dtype_bytes
        bytes_wt  = channels * kh * kw * dtype_bytes
        bytes_out = batch * channels * h * w * dtype_bytes
        total_bytes = float(bytes_in + bytes_wt + bytes_out)
        return flops, total_bytes

    @staticmethod
    def layer_norm(batch: int, seq: int, hidden: int,
                   dtype_bytes: int = 4) -> tuple[float, float]:
        """
        Layer normalization: mean, variance, scale, shift.
        FLOPs ≈ 7 × B × S × H  (mean, var, normalize, scale, shift)
        """
        flops = float(7 * batch * seq * hidden)
        total_bytes = float(2 * batch * seq * hidden * dtype_bytes +   # input + output
                            2 * hidden * dtype_bytes)                   # gamma + beta
        return flops, total_bytes

    @staticmethod
    def embedding(vocab: int, batch: int, seq: int, dim: int,
                  dtype_bytes: int = 4) -> tuple[float, float]:
        """
        Embedding lookup — compute-light, memory-heavy.
        FLOPs ≈ B × S (just index lookups)
        """
        flops = float(batch * seq)
        bytes_table = vocab * dim * dtype_bytes
        bytes_out   = batch * seq * dim * dtype_bytes
        total_bytes = float(bytes_table + bytes_out)
        return flops, total_bytes


# ─────────────────────────────────────────────────────────────────────────────
# WORKLOAD COMPUTER
# ─────────────────────────────────────────────────────────────────────────────

DTYPE_BYTES = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1, "int4": 0.5}

def compute_workload(op: str, cfg: Dict[str, Any], dtype: str = "fp32") -> WorkloadMetrics:
    """
    Dispatch to the correct operator model and return WorkloadMetrics.
    """
    db = DTYPE_BYTES.get(dtype, 4)
    op = op.lower()

    if op == "conv2d":
        flops, bytes_ = OperatorModel.conv2d(
            batch=cfg.get("batch", 1),
            ic=cfg.get("ic", 64),
            oc=cfg.get("oc", 64),
            h=cfg.get("h", 32),
            w=cfg.get("w", 32),
            kh=cfg.get("kh", 3),
            kw=cfg.get("kw", 3),
            stride=cfg.get("stride", 1),
            padding=cfg.get("padding", 1),
            groups=cfg.get("groups", 1),
            dtype_bytes=db,
        )
        param_count = cfg.get("oc", 64) * cfg.get("ic", 64) * cfg.get("kh", 3) * cfg.get("kw", 3)

    elif op == "matmul":
        flops, bytes_ = OperatorModel.matmul(
            batch=cfg.get("batch", 1),
            m=cfg.get("m", 1024),
            n=cfg.get("n", 1024),
            k=cfg.get("k", 1024),
            dtype_bytes=db,
        )
        param_count = cfg.get("m", 1024) * cfg.get("k", 1024)

    elif op == "attention":
        flops, bytes_ = OperatorModel.attention(
            batch=cfg.get("batch", 1),
            heads=cfg.get("heads", 12),
            seq=cfg.get("seq", 512),
            dim=cfg.get("dim", 64),
            dtype_bytes=db,
        )
        param_count = 4 * (cfg.get("heads", 12) * cfg.get("dim", 64)) ** 2

    elif op == "linear":
        flops, bytes_ = OperatorModel.linear(
            batch=cfg.get("batch", 1),
            seq=cfg.get("seq", 1),
            in_feat=cfg.get("in_feat", 768),
            out_feat=cfg.get("out_feat", 3072),
            dtype_bytes=db,
        )
        param_count = cfg.get("in_feat", 768) * cfg.get("out_feat", 3072)

    elif op == "depthwise_conv2d":
        flops, bytes_ = OperatorModel.depthwise_conv2d(
            batch=cfg.get("batch", 1),
            channels=cfg.get("channels", 64),
            h=cfg.get("h", 56),
            w=cfg.get("w", 56),
            kh=cfg.get("kh", 3),
            kw=cfg.get("kw", 3),
            dtype_bytes=db,
        )
        param_count = cfg.get("channels", 64) * cfg.get("kh", 3) * cfg.get("kw", 3)

    elif op == "layer_norm":
        flops, bytes_ = OperatorModel.layer_norm(
            batch=cfg.get("batch", 1),
            seq=cfg.get("seq", 512),
            hidden=cfg.get("hidden", 768),
            dtype_bytes=db,
        )
        param_count = 2 * cfg.get("hidden", 768)

    elif op == "embedding":
        flops, bytes_ = OperatorModel.embedding(
            vocab=cfg.get("vocab", 50257),
            batch=cfg.get("batch", 1),
            seq=cfg.get("seq", 512),
            dim=cfg.get("dim", 768),
            dtype_bytes=db,
        )
        param_count = cfg.get("vocab", 50257) * cfg.get("dim", 768)

    else:
        raise ValueError(f"Unknown operator: {op}. Supported: conv2d, matmul, attention, "
                         "linear, depthwise_conv2d, layer_norm, embedding")

    ai = flops / max(bytes_, 1.0)

    return WorkloadMetrics(
        total_flops=flops,
        total_bytes=bytes_,
        arithmetic_intensity=ai,
        batch_size=cfg.get("batch", 1),
        param_count=int(param_count),
        op_type=op,
        dtype_bytes=db,
    )


# ─────────────────────────────────────────────────────────────────────────────
# HARDWARE FEATURE EXTRACTOR
# ─────────────────────────────────────────────────────────────────────────────

MAX_KNOWN_CLOCK = 3.0   # GHz — normalization constant

def compute_hardware_features(hw: HardwareSpec) -> HardwareFeatures:
    """
    Derive architecture-agnostic features from raw hardware specs.
    These become inputs to the DL correction model.
    """
    compute_per_sm = hw.fp32_tflops / max(hw.sm_count, 1)
    mem_bw_per_sm  = hw.mem_bw     / max(hw.sm_count, 1)

    # Ridge point: AI at which workload transitions from memory- to compute-bound
    # Units: FLOPs / Byte
    ridge = (hw.fp32_tflops * 1e12) / (hw.mem_bw * 1e9)

    # Cache pressure: higher L2 relative to bandwidth → less pressure
    cache_pressure = hw.l2_cache / max(hw.mem_bw, 1.0)

    l2_per_sm = hw.l2_cache / max(hw.sm_count, 1)
    clock_norm = hw.clock_speed / MAX_KNOWN_CLOCK

    return HardwareFeatures(
        compute_per_sm=compute_per_sm,
        mem_bw_per_sm=mem_bw_per_sm,
        flops_to_bw_ratio=ridge,
        cache_pressure_est=cache_pressure,
        sm_count=hw.sm_count,
        l2_per_sm=l2_per_sm,
        clock_normalized=clock_norm,
    )


# ─────────────────────────────────────────────────────────────────────────────
# ROOFLINE MODEL
# ─────────────────────────────────────────────────────────────────────────────

def compute_roofline(workload: WorkloadMetrics, hw: HardwareSpec) -> RooflineResult:
    """
    Roofline model: theoretical lower bound on kernel execution time.

    T_compute = FLOPs / (peak_TFLOPS × 1e12)
    T_memory  = Bytes / (peak_BW × 1e9)
    T_roofline= max(T_compute, T_memory)

    The workload is memory-bound if its arithmetic intensity < ridge point.
    """
    tflops_hz = hw.fp32_tflops * 1e12   # FLOPs/sec
    bw_hz     = hw.mem_bw     * 1e9     # Bytes/sec

    t_compute = workload.total_flops / tflops_hz
    t_memory  = workload.total_bytes / bw_hz
    t_roofline = max(t_compute, t_memory)

    ridge_point = tflops_hz / bw_hz     # FLOPs/Byte

    is_memory_bound = workload.arithmetic_intensity < ridge_point

    # Utilization ratios (1.0 = fully saturating that resource)
    util_compute = t_roofline / max(t_compute, 1e-30)
    util_memory  = t_roofline / max(t_memory,  1e-30)

    return RooflineResult(
        t_compute=t_compute,
        t_memory=t_memory,
        t_roofline=t_roofline,
        ridge_point=ridge_point,
        is_memory_bound=is_memory_bound,
        utilization_compute=min(util_compute, 1.0),
        utilization_memory=min(util_memory, 1.0),
    )


# ─────────────────────────────────────────────────────────────────────────────
# BUILT-IN GPU PRESETS
# ─────────────────────────────────────────────────────────────────────────────

GPU_PRESETS: Dict[str, HardwareSpec] = {
    "A100_80GB": HardwareSpec(
        name="A100 (80GB)", vendor="NVIDIA",
        fp32_tflops=19.5, mem_bw=2000, sm_count=108,
        l2_cache=40, clock_speed=1.41, fp16_tflops=77.97,
    ),
    "H100_SXM5": HardwareSpec(
        name="H100 SXM5", vendor="NVIDIA",
        fp32_tflops=51.2, mem_bw=3350, sm_count=132,
        l2_cache=50, clock_speed=1.83, fp16_tflops=204.9,
    ),
    "GTX_1650": HardwareSpec(
        name="GTX 1650", vendor="NVIDIA",
        fp32_tflops=2.98, mem_bw=128, sm_count=14,
        l2_cache=1, clock_speed=1.56, fp16_tflops=5.96,
    ),
    
    "GTX_1080Ti": HardwareSpec(
        name="GTX 1080 Ti", vendor="NVIDIA",
        fp32_tflops=11.3, mem_bw=484, sm_count=28,
        l2_cache=2.75, clock_speed=1.58, fp16_tflops=11.3,
    ),
    
    "P100": HardwareSpec(
        name="P100", vendor="NVIDIA",
        fp32_tflops=9.3, mem_bw=732, sm_count=56,
        l2_cache=4, clock_speed=1.33, fp16_tflops=18.7,
    ),
    
    "Titan_Xp": HardwareSpec(
        name="Titan Xp", vendor="NVIDIA",
        fp32_tflops=12.1, mem_bw=547, sm_count=30,
        l2_cache=3, clock_speed=1.58, fp16_tflops=12.1,
    ),
    
    "M40": HardwareSpec(
        name="M40", vendor="NVIDIA",
        fp32_tflops=6.8, mem_bw=288, sm_count=24,
        l2_cache=3, clock_speed=1.11, fp16_tflops=6.8,
    ),
    
    "AMD_MI25": HardwareSpec(
        name="AMD MI25", vendor="AMD",
        fp32_tflops=12.3, mem_bw=484, sm_count=64,
        l2_cache=4, clock_speed=1.5, fp16_tflops=24.6,
    ),
    
    "AMD_Vega_FE": HardwareSpec(
        name="Vega FE", vendor="AMD",
        fp32_tflops=13.1, mem_bw=483, sm_count=64,
        l2_cache=4, clock_speed=1.6, fp16_tflops=26.2,
    ),
    "RTX4090": HardwareSpec(
        name="RTX 4090", vendor="NVIDIA",
        fp32_tflops=82.6, mem_bw=1008, sm_count=128,
        l2_cache=72, clock_speed=2.52, fp16_tflops=165.2,
    ),
        "Tesla_T4": HardwareSpec(
        name="Tesla T4", vendor="NVIDIA",
        fp32_tflops=8.1, mem_bw=300, sm_count=40,
        l2_cache=4, clock_speed=1.59, fp16_tflops=65.0,
    ),
        "GTX_1650": HardwareSpec(
        name="GTX 1650", vendor="NVIDIA",
        fp32_tflops=2.98, mem_bw=128, sm_count=14,
        l2_cache=1, clock_speed=1.56, fp16_tflops=5.96,
    ),

    "RTX3090": HardwareSpec(
        name="RTX 3090", vendor="NVIDIA",
        fp32_tflops=35.6, mem_bw=936, sm_count=82,
        l2_cache=6, clock_speed=1.70, fp16_tflops=71.2,
    ),
    "RTX3080": HardwareSpec(
        name="RTX 3080", vendor="NVIDIA",
        fp32_tflops=29.8, mem_bw=760, sm_count=68,
        l2_cache=5, clock_speed=1.71, fp16_tflops=59.6,
    ),
    "V100_32GB": HardwareSpec(
        name="V100 (32GB)", vendor="NVIDIA",
        fp32_tflops=14.0, mem_bw=900, sm_count=80,
        l2_cache=6, clock_speed=1.38, fp16_tflops=112.0,
    ),
    "AMD_MI250X": HardwareSpec(
        name="AMD MI250X", vendor="AMD",
        fp32_tflops=47.9, mem_bw=3276, sm_count=220,
        l2_cache=16, clock_speed=1.70, fp16_tflops=95.7,
        has_tensor_cores=False,
    ),
    "AMD_MI300X": HardwareSpec(
        name="AMD MI300X", vendor="AMD",
        fp32_tflops=163.4, mem_bw=5300, sm_count=304,
        l2_cache=256, clock_speed=2.10, fp16_tflops=326.7,
        has_tensor_cores=False,
    ),
    "AMD_RX7900XTX": HardwareSpec(
        name="AMD RX 7900 XTX", vendor="AMD",
        fp32_tflops=61.4, mem_bw=960, sm_count=96,
        l2_cache=96, clock_speed=2.50, fp16_tflops=122.8,
        has_tensor_cores=False,
    ),
    "Intel_Arc_A770": HardwareSpec(
        name="Intel Arc A770", vendor="Intel",
        fp32_tflops=19.66, mem_bw=560, sm_count=32,
        l2_cache=16, clock_speed=2.10, fp16_tflops=39.3,
    ),
    "Intel_PVC": HardwareSpec(
        name="Intel Ponte Vecchio", vendor="Intel",
        fp32_tflops=52.0, mem_bw=3276, sm_count=128,
        l2_cache=408, clock_speed=1.55, fp16_tflops=419.0,
    ),
}
