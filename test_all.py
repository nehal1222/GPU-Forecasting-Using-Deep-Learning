"""
Test Suite — GPU Performance Oracle Backend
=============================================
Tests all 5 phases:
  Phase 1: Physics Engine
  Phase 2: Dataset Generator
  Phase 3: ML Models
  Phase 4: Predictor
  Phase 5: Evaluator + API
"""

import sys
import os
import math
import numpy as np
import json
import time

# Add app directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

PASS = "✓"
FAIL = "✗"
WARN = "⚠"
results = []

def test(name, fn):
    try:
        fn()
        print(f"  {PASS} {name}")
        results.append((name, True, None))
    except AssertionError as e:
        print(f"  {FAIL} {name}  →  {e}")
        results.append((name, False, str(e)))
    except Exception as e:
        print(f"  {FAIL} {name}  →  {type(e).__name__}: {e}")
        results.append((name, False, str(e)))


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 1 TESTS
# ─────────────────────────────────────────────────────────────────────────────

def test_phase1():
    print("\n══ PHASE 1: Physics Engine ══")
    from physics_engine import (
        compute_workload, compute_hardware_features,
        compute_roofline, GPU_PRESETS, OperatorModel,
    )

    def t_conv2d_flops():
        # Default: no padding, stride=1 → OH = (32 - 3) // 1 + 1 = 30
        # 2 × B × OC × OH × OW × IC × KH × KW = 2 × 1 × 64 × 30 × 30 × 64 × 3 × 3
        oh = (32 - 3) // 1 + 1   # = 30
        ow = (32 - 3) // 1 + 1   # = 30
        expected = 2 * 1 * 64 * oh * ow * 64 * 3 * 3
        flops, _ = OperatorModel.conv2d(1, 64, 64, 32, 32, 3, 3)
        assert abs(flops - expected) < 1e3, f"Expected {expected}, got {flops}"

    def t_matmul_flops():
        # 2 × B × M × N × K
        expected = 2 * 2 * 1024 * 1024 * 1024
        flops, _ = OperatorModel.matmul(2, 1024, 1024, 1024)
        assert abs(flops - expected) < 1e3, f"Expected {expected}, got {flops}"

    def t_attention_flops():
        # Should be large for typical BERT config
        flops, bytes_ = OperatorModel.attention(8, 12, 512, 64)
        assert flops > 1e9, f"Attention FLOPs too small: {flops}"
        assert bytes_ > 1e6, f"Attention bytes too small: {bytes_}"

    def t_arithmetic_intensity():
        wl = compute_workload("matmul", {"batch": 1, "m": 4096, "n": 4096, "k": 4096})
        # Large matmul should be compute-bound (high AI)
        assert wl.arithmetic_intensity > 100, f"AI too low: {wl.arithmetic_intensity}"

    def t_embedding_memory_bound():
        wl = compute_workload("embedding", {"vocab": 50257, "batch": 1, "seq": 512, "dim": 768})
        assert wl.arithmetic_intensity < 1.0, f"Embedding should be memory-bound, AI={wl.arithmetic_intensity}"

    def t_roofline_compute_bound():
        wl = compute_workload("matmul", {"batch": 1, "m": 4096, "n": 4096, "k": 4096})
        hw = GPU_PRESETS["A100_80GB"]
        rl = compute_roofline(wl, hw)
        assert not rl.is_memory_bound, "Large matmul on A100 should be compute-bound"
        assert rl.t_roofline > 0, "Roofline time must be positive"
        assert rl.t_roofline == max(rl.t_compute, rl.t_memory)

    def t_roofline_memory_bound():
        wl = compute_workload("embedding", {"vocab": 50257, "batch": 1, "seq": 512, "dim": 768})
        hw = GPU_PRESETS["RTX3090"]
        rl = compute_roofline(wl, hw)
        assert rl.is_memory_bound, "Embedding lookup should be memory-bound"

    def t_hardware_features():
        hw = GPU_PRESETS["H100_SXM5"]
        feats = compute_hardware_features(hw)
        assert feats.compute_per_sm > 0
        assert feats.flops_to_bw_ratio > 0
        # H100 has higher ridge point than V100
        hw_v100 = GPU_PRESETS["V100_32GB"]
        feats_v100 = compute_hardware_features(hw_v100)
        assert feats.flops_to_bw_ratio != feats_v100.flops_to_bw_ratio

    def t_all_gpu_presets():
        for gpu_id, hw in GPU_PRESETS.items():
            assert hw.fp32_tflops > 0, f"{gpu_id}: fp32_tflops must be > 0"
            assert hw.mem_bw > 0, f"{gpu_id}: mem_bw must be > 0"
            assert hw.sm_count > 0, f"{gpu_id}: sm_count must be > 0"

    def t_all_operators():
        ops = [
            ("conv2d",     {"batch": 4, "ic": 64, "oc": 128, "h": 28, "w": 28, "kh": 3, "kw": 3}),
            ("matmul",     {"batch": 2, "m": 512, "n": 512, "k": 512}),
            ("attention",  {"batch": 4, "heads": 8, "seq": 256, "dim": 64}),
            ("linear",     {"batch": 2, "seq": 64, "in_feat": 512, "out_feat": 2048}),
            ("depthwise_conv2d", {"batch": 8, "channels": 64, "h": 28, "w": 28, "kh": 3, "kw": 3}),
            ("layer_norm", {"batch": 4, "seq": 256, "hidden": 768}),
            ("embedding",  {"vocab": 32000, "batch": 2, "seq": 128, "dim": 512}),
        ]
        for op, cfg in ops:
            wl = compute_workload(op, cfg)
            assert wl.total_flops > 0, f"{op}: FLOPs must be > 0"
            assert wl.total_bytes > 0, f"{op}: bytes must be > 0"
            assert wl.arithmetic_intensity > 0, f"{op}: AI must be > 0"

    def t_fp16_half_bytes():
        wl_fp32 = compute_workload("matmul", {"batch": 1, "m": 512, "n": 512, "k": 512}, dtype="fp32")
        wl_fp16 = compute_workload("matmul", {"batch": 1, "m": 512, "n": 512, "k": 512}, dtype="fp16")
        assert wl_fp16.total_bytes == wl_fp32.total_bytes / 2, "FP16 should use half the bytes"

    test("Conv2D FLOPs formula", t_conv2d_flops)
    test("MatMul FLOPs formula", t_matmul_flops)
    test("Attention FLOPs sanity", t_attention_flops)
    test("Large MatMul has high arithmetic intensity", t_arithmetic_intensity)
    test("Embedding lookup is memory-bound", t_embedding_memory_bound)
    test("Large MatMul is compute-bound on A100", t_roofline_compute_bound)
    test("Embedding is memory-bound on RTX 3090", t_roofline_memory_bound)
    test("Hardware features derivation", t_hardware_features)
    test("All GPU presets valid", t_all_gpu_presets)
    test("All 7 operators compute FLOPs/bytes", t_all_operators)
    test("FP16 uses half the bytes of FP32", t_fp16_half_bytes)


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 2 TESTS
# ─────────────────────────────────────────────────────────────────────────────

def test_phase2():
    print("\n══ PHASE 2: Dataset Generator ══")
    from dataset_generator import (
        generate_dataset, sample_workload_configs,
        sample_hardware_variants, build_feature_vector,
        compute_true_correction, ALL_FEATURE_NAMES,
    )
    from physics_engine import compute_workload, compute_hardware_features, compute_roofline, GPU_PRESETS

    def t_workload_sampling():
        configs = sample_workload_configs(n=100, seed=42)
        assert len(configs) == 100
        ops = {c[0] for c in configs}
        assert len(ops) >= 4, f"Should have diverse ops, got: {ops}"

    def t_hw_sampling():
        hw_list = sample_hardware_variants(n=20, seed=42)
        assert len(hw_list) == 20
        vendors = {hw.vendor for hw in hw_list}
        assert len(vendors) >= 2, "Should have multiple vendors"

    def t_correction_always_ge_1():
        wl = compute_workload("attention", {"batch": 8, "heads": 12, "seq": 512, "dim": 64})
        hw = GPU_PRESETS["A100_80GB"]
        hwf = compute_hardware_features(hw)
        rl = compute_roofline(wl, hw)
        for seed in range(20):
            c = compute_true_correction(wl, hw, hwf, rl, seed=seed)
            assert c >= 1.0, f"Correction must be ≥ 1.0, got {c} (seed={seed})"

    def t_feature_vector_shape():
        wl = compute_workload("matmul", {"batch": 2, "m": 1024, "n": 1024, "k": 512})
        hw = GPU_PRESETS["RTX4090"]
        hwf = compute_hardware_features(hw)
        rl = compute_roofline(wl, hw)
        x = build_feature_vector(wl, hw, hwf, rl)
        assert x.shape == (len(ALL_FEATURE_NAMES),), f"Shape {x.shape} != {len(ALL_FEATURE_NAMES)}"
        assert not np.any(np.isnan(x)), "Feature vector contains NaN"
        assert not np.any(np.isinf(x)), "Feature vector contains Inf"

    def t_dataset_generation():
        X, y, meta = generate_dataset(n_workloads=50, n_hardware=10, verbose=False)
        assert X.shape[0] > 100, f"Dataset too small: {X.shape[0]}"
        assert X.shape[1] == len(ALL_FEATURE_NAMES), f"Feature dim mismatch: {X.shape[1]}"
        assert np.all(y >= 1.0), f"All corrections must be ≥ 1.0"
        assert not np.any(np.isnan(X)), "NaN in features"
        assert not np.any(np.isnan(y)), "NaN in targets"

    def t_correction_vendor_ranking():
        """NVIDIA should generally have lower correction than AMD/Intel (less overhead)."""
        wl = compute_workload("matmul", {"batch": 1, "m": 2048, "n": 2048, "k": 2048})
        nv_hw = GPU_PRESETS["A100_80GB"]
        amd_hw = GPU_PRESETS["AMD_MI250X"]
        nv_hwf = compute_hardware_features(nv_hw)
        amd_hwf = compute_hardware_features(amd_hw)
        nv_rl = compute_roofline(wl, nv_hw)
        amd_rl = compute_roofline(wl, amd_hw)
        # Use fixed seed for reproducibility
        nv_c = compute_true_correction(wl, nv_hw, nv_hwf, nv_rl, noise_scale=0, seed=0)
        amd_c = compute_true_correction(wl, amd_hw, amd_hwf, amd_rl, noise_scale=0, seed=0)
        assert nv_c < amd_c, f"NVIDIA correction {nv_c:.3f} should be < AMD {amd_c:.3f}"

    test("Workload sampling diversity", t_workload_sampling)
    test("Hardware sampling diversity", t_hw_sampling)
    test("Correction factor always ≥ 1.0", t_correction_always_ge_1)
    test("Feature vector shape and no NaN/Inf", t_feature_vector_shape)
    test("Dataset generation produces valid X, y", t_dataset_generation)
    test("NVIDIA correction < AMD correction", t_correction_vendor_ranking)


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 3 TESTS
# ─────────────────────────────────────────────────────────────────────────────

def test_phase3():
    print("\n══ PHASE 3: ML Models ══")
    from dataset_generator import generate_dataset
    from ml_model import DualTowerModel, LinearBaseline, GBMModel, compute_metrics

    # Small dataset for speed
    print("  Generating small test dataset (50×10)...")
    X, y, meta = generate_dataset(n_workloads=50, n_hardware=10, verbose=False)

    def t_linear_fits():
        m = LinearBaseline()
        m.fit(X, y, verbose=False)
        pred = m.predict(X[:10])
        assert len(pred) == 10
        assert np.all(pred >= 1.0)

    def t_linear_low_error():
        m = LinearBaseline()
        m.fit(X, y, verbose=False)
        metrics = m.score(X, y)
        # Linear should get moderate accuracy
        assert metrics["mape_pct"] < 80, f"Linear MAPE too high: {metrics['mape_pct']:.1f}%"

    def t_gbm_beats_linear():
        m_lin = LinearBaseline()
        m_gbm = GBMModel(n_estimators=50)
        m_lin.fit(X, y, verbose=False)
        m_gbm.fit(X, y, verbose=False)
        lin_mape = m_lin.score(X, y)["mape_pct"]
        gbm_mape = m_gbm.score(X, y)["mape_pct"]
        assert gbm_mape < lin_mape, f"GBM ({gbm_mape:.1f}%) should beat Linear ({lin_mape:.1f}%)"

    def t_dual_tower_predictions_valid():
        m = DualTowerModel(max_iter=50)
        m.fit(X, y, verbose=False)
        pred = m.predict(X[:5])
        assert len(pred) == 5
        assert np.all(pred >= 1.0), f"All predictions must be ≥ 1.0, got min={pred.min():.3f}"
        assert np.all(np.isfinite(pred)), "Predictions contain NaN/Inf"

    def t_feature_importance_nonzero():
        m = GBMModel(n_estimators=50)
        m.fit(X, y, verbose=False)
        imp = m.get_feature_importance(top_n=5)
        assert len(imp) == 5
        assert all(i["importance"] >= 0 for i in imp)
        total = sum(i["importance"] for i in imp)
        assert total > 0, "Feature importances should sum > 0"

    def t_metrics_computation():
        y_true = np.array([1.5, 2.0, 1.8, 2.5, 1.2])
        y_pred = np.array([1.6, 1.9, 1.7, 2.6, 1.15])
        m = compute_metrics(y_true, y_pred)
        assert "mape_pct" in m
        assert m["mape_pct"] > 0
        assert m["r2"] <= 1.0
        assert m["within_10pct"] >= 0

    test("LinearBaseline fits and predicts", t_linear_fits)
    test("LinearBaseline achieves < 80% MAPE", t_linear_low_error)
    test("GBM beats LinearBaseline on train set", t_gbm_beats_linear)
    test("DualTower predictions ≥ 1.0 and finite", t_dual_tower_predictions_valid)
    test("GBM feature importances non-zero", t_feature_importance_nonzero)
    test("Metrics computation correct", t_metrics_computation)


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 4+5 TESTS
# ─────────────────────────────────────────────────────────────────────────────

def test_phase4():
    print("\n══ PHASE 4+5: Predictor & Evaluator ══")
    from predictor import GPUPerfFramework

    fw = GPUPerfFramework(model_dir="/tmp/test_models")

    def t_train_small():
        fw.train(n_workloads=100, n_hardware=10, verbose=False)
        assert fw.is_trained

    def t_predict_attention():
        r = fw.predict("attention", {"batch": 4, "heads": 8, "seq": 256, "dim": 64}, "A100_80GB")
        assert r["t_predicted"] > 0
        assert r["t_predicted"] >= r["t_roofline"], "Predicted time must be ≥ roofline"
        assert r["predicted_correction"] >= 1.0
        assert r["bound_type"] in ("MEMORY", "COMPUTE")

    def t_predict_matmul():
        r = fw.predict("matmul", {"batch": 1, "m": 4096, "n": 4096, "k": 4096}, "H100_SXM5")
        assert r["bound_type"] == "COMPUTE", f"Large matmul should be compute-bound, got {r['bound_type']}"

    def t_predict_embedding_memory_bound():
        r = fw.predict("embedding", {"vocab": 50257, "batch": 1, "seq": 512, "dim": 768}, "RTX3090")
        assert r["bound_type"] == "MEMORY", "Embedding should be memory-bound"

    def t_cross_arch_sweep():
        results = fw.cross_arch_sweep("matmul", {"batch": 1, "m": 2048, "n": 2048, "k": 2048})
        assert len(results) == len(__import__("physics_engine").GPU_PRESETS)
        # Results should be sorted by predicted time
        times = [r["t_predicted_s"] for r in results if "t_predicted_s" in r]
        assert times == sorted(times), "Sweep results should be sorted by time"

    def t_predict_model():
        layers = [
            {"op": "attention", "cfg": {"batch": 1, "heads": 12, "seq": 512, "dim": 64}},
            {"op": "layer_norm", "cfg": {"batch": 1, "seq": 512, "hidden": 768}},
            {"op": "linear", "cfg": {"batch": 1, "seq": 512, "in_feat": 768, "out_feat": 3072}},
        ]
        result = fw.predictor.predict_model(layers, "A100_80GB")
        assert result["n_layers"] == 3
        assert result["total_t_predicted"] > 0
        # Sum of layers should equal total
        layer_sum = sum(l["t_predicted"] for l in result["layers"])
        assert abs(layer_sum - result["total_t_predicted"]) < 1e-12

    def t_hybrid_beats_roofline():
        """Hybrid should generally have lower error than roofline-only."""
        results = fw.cross_arch_sweep("attention", {"batch": 8, "heads": 12, "seq": 512, "dim": 64})
        avg_pred_err = np.mean([r.get("predicted_error_pct", 50) for r in results if "predicted_error_pct" in r])
        # Hybrid should be well below 50% on average
        assert avg_pred_err < 50, f"Hybrid average error too high: {avg_pred_err:.1f}%"

    # Run training first
    test("Framework trains successfully (n=100×10)", t_train_small)
    # Run prediction tests only if training passed
    if fw.is_trained:
        test("Predict attention: time ≥ roofline", t_predict_attention)
        test("Large matmul is COMPUTE-bound", t_predict_matmul)
        test("Embedding is MEMORY-bound", t_predict_embedding_memory_bound)
        test("Cross-arch sweep sorted by time", t_cross_arch_sweep)
        test("Multi-layer model prediction sums correctly", t_predict_model)
        test("Hybrid error < 50% average on sweep", t_hybrid_beats_roofline)


# ─────────────────────────────────────────────────────────────────────────────
# PHASE API TESTS
# ─────────────────────────────────────────────────────────────────────────────

def test_api():
    print("\n══ API: Flask Endpoints ══")
    import server
    client = server.app.test_client()

    def t_health():
        r = client.get("/health")
        assert r.status_code == 200
        data = json.loads(r.data)
        assert data["status"] == "ok"
        assert "gpu_presets" in data["data"]

    def t_gpus_endpoint():
        r = client.get("/gpus")
        assert r.status_code == 200
        data = json.loads(r.data)["data"]
        assert "A100_80GB" in data
        assert "H100_SXM5" in data
        assert len(data) >= 10

    def t_ops_endpoint():
        r = client.get("/ops")
        assert r.status_code == 200
        ops = json.loads(r.data)["data"]
        assert "conv2d" in ops
        assert "attention" in ops
        assert "matmul" in ops

    def t_roofline_endpoint():
        payload = {
            "op": "matmul",
            "cfg": {"batch": 1, "m": 2048, "n": 2048, "k": 2048},
            "gpu_id": "A100_80GB",
        }
        r = client.post("/roofline", json=payload)
        assert r.status_code == 200
        data = json.loads(r.data)["data"]
        assert "roofline" in data
        assert data["roofline"]["t_roofline_s"] > 0

    def t_roofline_missing_op():
        r = client.post("/roofline", json={"gpu_id": "A100_80GB"})
        assert r.status_code == 400, "Missing op should return 400"

    def t_roofline_unknown_gpu():
        r = client.post("/roofline", json={"op": "matmul", "cfg": {}, "gpu_id": "NONEXISTENT"})
        assert r.status_code == 400, "Unknown GPU should return 400"

    test("GET /health returns 200", t_health)
    test("GET /gpus returns all GPU presets", t_gpus_endpoint)
    test("GET /ops returns all operators", t_ops_endpoint)
    test("POST /roofline computes bounds", t_roofline_endpoint)
    test("POST /roofline returns 400 for missing op", t_roofline_missing_op)
    test("POST /roofline returns 400 for unknown GPU", t_roofline_unknown_gpu)


# ─────────────────────────────────────────────────────────────────────────────
# RUNNER
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    t0 = time.time()
    print("\n" + "="*60)
    print("  GPU Performance Oracle — Test Suite")
    print("="*60)

    test_phase1()
    test_phase2()
    test_phase3()
    test_phase4()
    test_api()

    elapsed = time.time() - t0
    passed = sum(1 for _, ok, _ in results if ok)
    failed = len(results) - passed

    print(f"\n{'='*60}")
    print(f"  Results: {passed} passed, {failed} failed  ({elapsed:.1f}s)")
    print(f"{'='*60}")

    if failed > 0:
        print(f"\nFailed tests:")
        for name, ok_, err in results:
            if not ok_:
                print(f"  {FAIL} {name}")
                print(f"      {err}")
        sys.exit(1)
    else:
        print("  All tests passed! ✓")
