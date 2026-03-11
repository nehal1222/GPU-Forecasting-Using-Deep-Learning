"""
Flask REST API — GPU Performance Oracle
=========================================
All endpoints for the GPU performance prediction framework.

Endpoints:
    POST /train              — Run Phase 2+3: generate dataset + train models
    POST /predict            — Run Phase 4: single prediction
    POST /predict/batch      — Predict for multiple GPU+workload pairs
    POST /predict/model      — Predict end-to-end model latency (layer sum)
    GET  /sweep              — Cross-architecture sweep for a workload
    GET  /roofline           — Roofline analysis only (Phase 1)
    GET  /gpus               — List all available GPU presets
    GET  /ops                — List all supported operators with schema
    GET  /status             — Model training status
    POST /evaluate           — Run Phase 5 full evaluation
    GET  /health             — Health check
"""

import os
import sys
import time
import json
import threading
import traceback
from pathlib import Path
from typing import Any, Dict

# Add app directory to path
sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, request, jsonify, Response
from flask import make_response

from physics_engine import (
    compute_workload, compute_hardware_features, compute_roofline,
    GPU_PRESETS,
)
from dataset_generator import build_feature_vector, compute_true_correction
from predictor import GPUPerfFramework
from ml_model import compute_metrics


# ─────────────────────────────────────────────────────────────────────────────
# APP SETUP
# ─────────────────────────────────────────────────────────────────────────────

app = Flask(__name__)
app.json.sort_keys = False

MODEL_DIR = Path(__file__).parent.parent / "models"
MODEL_DIR.mkdir(exist_ok=True)

# Global framework instance (lazy-initialized, thread-safe)
framework: GPUPerfFramework = GPUPerfFramework(model_dir=str(MODEL_DIR))
_train_lock = threading.Lock()
_train_status = {"state": "idle", "progress": "", "error": None, "result": None}


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def ok(data: Any, status: int = 200) -> Response:
    return jsonify({"status": "ok", "data": data}), status

def err(msg: str, status: int = 400) -> Response:
    return jsonify({"status": "error", "message": msg}), status

def cors(response: Response) -> Response:
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response

@app.after_request
def add_cors(response):
    return cors(response)

@app.errorhandler(Exception)
def handle_exception(e):
    tb = traceback.format_exc()
    return err(f"{type(e).__name__}: {str(e)}\n{tb}", 500)


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT: HEALTH
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return ok({
        "service": "GPU Performance Oracle",
        "version": "1.0.0",
        "model_trained": framework.is_trained,
        "gpu_presets": len(GPU_PRESETS),
        "timestamp": time.time(),
    })


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT: STATUS
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/status", methods=["GET"])
def status():
    return ok({
        "trained": framework.is_trained,
        "training_state": _train_status["state"],
        "training_progress": _train_status["progress"],
        "training_error": _train_status["error"],
        "training_result": _train_status["result"],
    })


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT: LIST GPUs
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/gpus", methods=["GET"])
def list_gpus():
    return ok({
        gpu_id: {
            "name": hw.name,
            "vendor": hw.vendor,
            "fp32_tflops": hw.fp32_tflops,
            "mem_bw_gb_s": hw.mem_bw,
            "sm_count": hw.sm_count,
            "l2_cache_mb": hw.l2_cache,
            "clock_ghz": hw.clock_speed,
        }
        for gpu_id, hw in GPU_PRESETS.items()
    })


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT: LIST OPERATORS
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/ops", methods=["GET"])
def list_ops():
    ops = {
        "conv2d": {
            "description": "2D Convolution",
            "params": {"batch": "int", "ic": "int (in channels)", "oc": "int (out channels)",
                       "h": "int (height)", "w": "int (width)",
                       "kh": "int (kernel h)", "kw": "int (kernel w)",
                       "stride": "int [1]", "padding": "int [0]", "groups": "int [1]"},
            "example": {"batch": 32, "ic": 256, "oc": 256, "h": 14, "w": 14, "kh": 3, "kw": 3},
        },
        "matmul": {
            "description": "Batched Matrix Multiplication",
            "params": {"batch": "int", "m": "int", "n": "int", "k": "int"},
            "example": {"batch": 1, "m": 4096, "n": 4096, "k": 4096},
        },
        "attention": {
            "description": "Multi-Head Self-Attention",
            "params": {"batch": "int", "heads": "int", "seq": "int", "dim": "int (head dim)"},
            "example": {"batch": 8, "heads": 12, "seq": 512, "dim": 64},
        },
        "linear": {
            "description": "Feed-Forward / Fully Connected",
            "params": {"batch": "int", "seq": "int", "in_feat": "int", "out_feat": "int"},
            "example": {"batch": 4, "seq": 1, "in_feat": 768, "out_feat": 3072},
        },
        "depthwise_conv2d": {
            "description": "Depthwise Separable Convolution",
            "params": {"batch": "int", "channels": "int", "h": "int", "w": "int",
                       "kh": "int", "kw": "int"},
            "example": {"batch": 16, "channels": 128, "h": 56, "w": 56, "kh": 3, "kw": 3},
        },
        "layer_norm": {
            "description": "Layer Normalization",
            "params": {"batch": "int", "seq": "int", "hidden": "int"},
            "example": {"batch": 8, "seq": 512, "hidden": 768},
        },
        "embedding": {
            "description": "Embedding Lookup",
            "params": {"vocab": "int", "batch": "int", "seq": "int", "dim": "int"},
            "example": {"vocab": 50257, "batch": 4, "seq": 512, "dim": 768},
        },
    }
    return ok(ops)


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT: PHASE 1 — ROOFLINE ONLY
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/roofline", methods=["GET", "POST"])
def roofline_endpoint():
    """
    Phase 1 only: compute roofline bounds for a workload + GPU.
    No ML model needed.

    Body (POST) or query params (GET):
        op: str
        cfg: dict (JSON)
        gpu_id: str
        dtype: str [fp32]
    """
    if request.method == "POST":
        body = request.get_json(force=True) or {}
    else:
        body = request.args.to_dict()
        if "cfg" in body:
            body["cfg"] = json.loads(body["cfg"])

    op     = body.get("op") or body.get("op_type")
    cfg    = body.get("cfg", {})
    gpu_id = body.get("gpu_id", "A100_80GB")
    dtype  = body.get("dtype", "fp32")

    if not op:
        return err("Missing 'op' field")
    if gpu_id not in GPU_PRESETS:
        return err(f"Unknown gpu_id '{gpu_id}'. Try GET /gpus")

    hw       = GPU_PRESETS[gpu_id]
    workload = compute_workload(op, cfg, dtype=dtype)
    hw_feats = compute_hardware_features(hw)
    rl       = compute_roofline(workload, hw)

    return ok({
        "gpu": hw.to_dict(),
        "workload": workload.to_dict(),
        "hw_features": {
            "compute_per_sm": hw_feats.compute_per_sm,
            "mem_bw_per_sm": hw_feats.mem_bw_per_sm,
            "ridge_point_flops_per_byte": hw_feats.flops_to_bw_ratio,
            "cache_pressure_est": hw_feats.cache_pressure_est,
        },
        "roofline": rl.to_dict(),
        "formula": {
            "t_compute": f"FLOPs / TFLOPs = {workload.total_flops:.3e} / {hw.fp32_tflops * 1e12:.3e}",
            "t_memory": f"Bytes / BW = {workload.total_bytes:.3e} / {hw.mem_bw * 1e9:.3e}",
            "t_roofline": f"max(t_compute, t_memory)",
        }
    })


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT: PHASE 2+3 — TRAIN
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/train", methods=["POST"])
def train_endpoint():
    """
    Phase 2+3: generate synthetic dataset and train all models.
    Runs asynchronously. Poll GET /status for progress.

    Body (optional):
        n_workloads: int [800]
        n_hardware: int [40]
        async: bool [true]
    """
    global _train_status

    body         = request.get_json(force=True) or {}
    n_workloads  = int(body.get("n_workloads", 800))
    n_hardware   = int(body.get("n_hardware", 40))
    run_async    = body.get("async", True)

    if _train_status["state"] == "running":
        return err("Training already in progress. Poll GET /status.", 409)

    def _train_job():
        global _train_status
        _train_status = {"state": "running", "progress": "Starting...", "error": None, "result": None}
        try:
            result = framework.train(
                n_workloads=n_workloads,
                n_hardware=n_hardware,
                verbose=True,
            )
            _train_status = {"state": "done", "progress": "Complete", "error": None, "result": result}
        except Exception as e:
            _train_status = {
                "state": "error",
                "progress": "Failed",
                "error": f"{type(e).__name__}: {str(e)}",
                "result": None,
            }

    if run_async:
        thread = threading.Thread(target=_train_job, daemon=True)
        thread.start()
        return ok({"message": "Training started asynchronously. Poll GET /status."})
    else:
        _train_job()
        return ok(_train_status["result"] if _train_status["state"] == "done"
                  else {"error": _train_status["error"]})


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT: PHASE 4 — PREDICT (single)
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/predict", methods=["POST"])
def predict_endpoint():
    """
    Phase 4: hybrid prediction for a single (op, cfg, gpu_id) triple.

    Body:
        op: str           — operator type (see GET /ops)
        cfg: dict         — operator config
        gpu_id: str       — GPU identifier (see GET /gpus)
        dtype: str        — fp32 | fp16 | bf16 | int8 [fp32]

    Returns:
        T_final = T_roofline × DL_correction
    """
    body = request.get_json(force=True) or {}

    op     = body.get("op") or body.get("op_type")
    cfg    = body.get("cfg", {})
    gpu_id = body.get("gpu_id", "A100_80GB")
    dtype  = body.get("dtype", "fp32")

    if not op:
        return err("Missing 'op' field")

    result = framework.predict(op, cfg, gpu_id, dtype)
    return ok(result)


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT: PHASE 4 — PREDICT BATCH
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/predict/batch", methods=["POST"])
def predict_batch_endpoint():
    """
    Predict for multiple (op, cfg, gpu_id) pairs in one call.

    Body:
        requests: list of {op, cfg, gpu_id, dtype}

    Returns:
        results: list of prediction results (same order)
    """
    body     = request.get_json(force=True) or {}
    requests = body.get("requests", [])

    if not requests:
        return err("Missing 'requests' list")
    if len(requests) > 100:
        return err("Max 100 requests per batch")

    results = []
    errors  = []
    for i, req in enumerate(requests):
        try:
            r = framework.predict(
                op=req.get("op", req.get("op_type")),
                cfg=req.get("cfg", {}),
                gpu_id=req.get("gpu_id", "A100_80GB"),
                dtype=req.get("dtype", "fp32"),
            )
            results.append({"index": i, "result": r})
        except Exception as e:
            errors.append({"index": i, "error": str(e)})

    return ok({"results": results, "errors": errors, "n_success": len(results)})


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT: PHASE 4 — PREDICT FULL MODEL
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/predict/model", methods=["POST"])
def predict_model_endpoint():
    """
    Predict end-to-end latency for a full DL model (sum of layers).

    Body:
        layers: list of {op, cfg}  — one per layer
        gpu_id: str
        dtype: str [fp32]

    Example (GPT-2 block):
        layers: [
            {"op": "attention", "cfg": {"batch": 1, "heads": 12, "seq": 1024, "dim": 64}},
            {"op": "layer_norm", "cfg": {"batch": 1, "seq": 1024, "hidden": 768}},
            {"op": "linear", "cfg": {"batch": 1, "seq": 1024, "in_feat": 768, "out_feat": 3072}},
            {"op": "linear", "cfg": {"batch": 1, "seq": 1024, "in_feat": 3072, "out_feat": 768}},
        ]
    """
    body   = request.get_json(force=True) or {}
    layers = body.get("layers", [])
    gpu_id = body.get("gpu_id", "A100_80GB")
    dtype  = body.get("dtype", "fp32")

    if not layers:
        return err("Missing 'layers' list")

    result = framework.predictor.predict_model(layers, gpu_id, dtype)
    return ok(result)


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT: CROSS-ARCHITECTURE SWEEP
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/sweep", methods=["GET", "POST"])
def sweep_endpoint():
    """
    Phase 5 cross-arch sweep: predict the same workload on ALL GPUs.

    Body (POST) or query params (GET):
        op: str
        cfg: dict
        dtype: str [fp32]

    Returns predictions for every GPU in GPU_PRESETS, sorted by predicted time.
    """
    if request.method == "POST":
        body = request.get_json(force=True) or {}
    else:
        body = request.args.to_dict()
        if "cfg" in body:
            body["cfg"] = json.loads(body["cfg"])

    op    = body.get("op") or body.get("op_type")
    cfg   = body.get("cfg", {})
    dtype = body.get("dtype", "fp32")

    if not op:
        return err("Missing 'op' field")

    results = framework.cross_arch_sweep(op, cfg, dtype)
    return ok({
        "op": op,
        "cfg": cfg,
        "dtype": dtype,
        "gpus": results,
        "fastest_gpu": results[0]["gpu_name"] if results else None,
        "slowest_gpu": results[-1]["gpu_name"] if results else None,
    })


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT: PHASE 5 — EVALUATE
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/evaluate", methods=["POST"])
def evaluate_endpoint():
    """
    Phase 5: run full evaluation suite.

    Body:
        n_workloads: int [400]
        n_hardware: int [20]

    Returns comprehensive accuracy metrics for all models.
    """
    if not framework.is_trained:
        return err("Model not trained yet. Call POST /train first.", 400)

    body        = request.get_json(force=True) or {}
    n_workloads = int(body.get("n_workloads", 400))
    n_hardware  = int(body.get("n_hardware", 20))

    from dataset_generator import generate_dataset
    from predictor import Evaluator

    X, y, meta = generate_dataset(n_workloads=n_workloads, n_hardware=n_hardware, verbose=False)
    evaluator  = Evaluator(framework.trainer)
    report     = evaluator.full_evaluation(X, y, meta, verbose=False)

    return ok({
        "n_samples": report.n_samples,
        "models": {
            "hybrid":       report.hybrid_metrics,
            "baseline_mlp": report.baseline_mlp_metrics,
            "linear":       report.linear_metrics,
            "gbm":          report.gbm_metrics,
            "roofline":     report.roofline_metrics,
        },
        "bound_type": {
            "memory_bound":  report.memory_bound_metrics,
            "compute_bound": report.compute_bound_metrics,
        },
        "per_vendor": report.per_vendor_metrics,
        "per_op":     report.per_op_metrics,
        "cross_arch": report.cross_arch_results,
        "feature_importance": report.feature_importance,
    })


# ─────────────────────────────────────────────────────────────────────────────
# ENDPOINT: QUICK DEMO — TRAIN + PREDICT IN ONE CALL
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/demo", methods=["GET"])
def demo_endpoint():
    """
    Quick demo: trains a small model and runs example predictions.
    Useful for verifying the system works end-to-end.
    """
    global _train_status

    if not framework.is_trained:
        _train_status = {"state": "running", "progress": "Demo training...", "error": None, "result": None}
        try:
            framework.train(n_workloads=200, n_hardware=15, verbose=False)
            _train_status["state"] = "done"
        except Exception as e:
            return err(f"Demo training failed: {e}", 500)

    demo_predictions = []
    demos = [
        ("attention", {"batch": 8, "heads": 12, "seq": 512, "dim": 64}, "A100_80GB"),
        ("matmul",    {"batch": 1, "m": 4096, "n": 4096, "k": 4096}, "H100_SXM5"),
        ("conv2d",    {"batch": 32, "ic": 256, "oc": 256, "h": 14, "w": 14, "kh": 3, "kw": 3}, "RTX4090"),
        ("linear",    {"batch": 4, "seq": 512, "in_feat": 768, "out_feat": 3072}, "AMD_MI250X"),
    ]

    for op, cfg, gpu_id in demos:
        try:
            result = framework.predict(op, cfg, gpu_id)
            demo_predictions.append({
                "op": op,
                "gpu": result["gpu_name"],
                "t_roofline": result["t_roofline_fmt"],
                "t_predicted": result["t_predicted_fmt"],
                "correction": result["predicted_correction"],
                "error_pct": result["predicted_error_pct"],
                "bound_type": result["bound_type"],
            })
        except Exception as e:
            demo_predictions.append({"op": op, "error": str(e)})

    return ok({
        "message": "Demo complete!",
        "predictions": demo_predictions,
        "available_endpoints": [
            "GET  /health",
            "GET  /gpus",
            "GET  /ops",
            "GET  /status",
            "POST /train",
            "POST /predict",
            "POST /predict/batch",
            "POST /predict/model",
            "GET  /roofline",
            "GET  /sweep  (or POST)",
            "POST /evaluate",
            "GET  /demo",
        ]
    })


# ─────────────────────────────────────────────────────────────────────────────
# STARTUP
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5050))
    print(f"\n{'='*60}")
    print(f"  GPU Performance Oracle — Backend API")
    print(f"  Running on http://0.0.0.0:{port}")
    print(f"  Start with: GET /demo  (trains + predicts)")
    print(f"{'='*60}\n")
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)

# ─────────────────────────────────────────────────────────────────────────────
# REAL TIMER ROUTES (improvement module) — added at module level
# ─────────────────────────────────────────────────────────────────────────────
try:
    from real_timer import register_real_timer_routes
    register_real_timer_routes(app, framework)
except Exception as _rt_err:
    pass  # real_timer optional — server works without it
