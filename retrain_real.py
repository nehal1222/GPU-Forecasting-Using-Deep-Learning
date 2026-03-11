"""
Real Data Retrainer - Quick Version
====================================
Trains model on 100% real measurements (no synthetic data).
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

# Import existing modules
from physics_engine import (
    compute_workload,
    compute_hardware_features,
    compute_roofline,
    GPU_PRESETS,
)
from dataset_generator import build_feature_vector
from ml_model import DualTowerModel


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="CSV file with real measurements")
    parser.add_argument("--report", action="store_true", help="Generate report")
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("TRAINING ON 100% REAL DATA")
    print("=" * 60)

    # Load CSV
    df = pd.read_csv(args.data)
    df = df[df["op"] != "embedding"]

    print(f"\n✓ Loaded {len(df)} measurements")
    print(f"  GPUs: {df['gpu_name'].nunique()}")
    print(f"  Operators: {df['op'].nunique()}")

    if args.report:
        print("\nGPU breakdown:")
        print(df["gpu_name"].value_counts())
        print("\nOperator breakdown:")
        print(df["op"].value_counts())

    # -------------------------
    # Build features
    # -------------------------
    X_list = []
    y_list = []

    for _, row in df.iterrows():
        try:
            # -------------------------
            # GPU matching
            # -------------------------
            gpu_name = row["gpu_name"]
            hw = None

            for _, preset_hw in GPU_PRESETS.items():
                if gpu_name.lower() in preset_hw.name.lower() or preset_hw.name.lower() in gpu_name.lower():
                    hw = preset_hw
                    break

            if hw is None:
                from physics_engine import HardwareSpec

                hw = HardwareSpec(
                    name=gpu_name,
                    vendor="NVIDIA",
                    fp32_tflops=20.0,
                    mem_bw=1000.0,
                    sm_count=80,
                    l2_cache=32.0,
                    clock_speed=1.5,
                )

            # -------------------------
            # Build operator config
            # -------------------------
            cfg = {}
            for col in row.index:
                if col in ["gpu_name", "op", "real_time_s", "source", "dtype"]:
                    continue

                if pd.notna(row[col]) and row[col] != 0:
                    if isinstance(row[col], (int, float)):
                        cfg[col] = float(row[col])
                    else:
                        cfg[col] = row[col]

            if "batch" not in cfg:
                cfg["batch"] = 1

            # -------------------------
            # Physics model
            # -------------------------
            dtype = row.get("dtype", "fp32")
            workload = compute_workload(row["op"], cfg, dtype=dtype)
            hw_feats = compute_hardware_features(hw)
            roofline = compute_roofline(workload, hw)

            x = build_feature_vector(workload, hw, hw_feats, roofline)

            real_time = float(row["real_time_s"])
            roof_time = max(roofline.t_roofline, 1e-15)

            if real_time <= 0:
                continue

            correction = real_time / roof_time

            if correction <= 0:
                continue

            X_list.append(x)
            y_list.append(correction)


        except Exception as e:
            print(f"Skipping row due to error: {e}")
            continue

    # -------------------------
    # After loop
    # -------------------------
    if len(X_list) == 0:
        raise ValueError(
            "No valid samples were built. Check dataset columns and workload computation."
        )

    X = np.vstack(X_list).astype(np.float32)
    y = np.array(y_list, dtype=np.float32)

    print(f"\n✓ Built {len(X)} valid samples")
    print(f"  Correction range: {y.min():.2f} - {y.max():.2f}")

    # -------------------------
    # Split
    # -------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42
    )

    print(f"\n  Train: {len(X_train)}")
    print(f"  Test:  {len(X_test)}")

    # -------------------------
    # Train
    # -------------------------
    print("\n  Training model...")
    model = DualTowerModel(max_iter=500)
    model.fit(X_train, y_train, verbose=True)

    # -------------------------
    # Evaluate
    # -------------------------
    metrics = model.score(X_test, y_test)

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"  Test MAPE:      {metrics['mape_pct']:.2f}%")
    print(f"  Median error:   {metrics['median_pct_error']:.2f}%")
    print(f"  Within 10%:     {metrics['within_10pct']:.1f}%")
    print(f"  R²:             {metrics['r2']:.4f}")

    # -------------------------
    # Save model
    # -------------------------
    import pickle

    Path("models").mkdir(exist_ok=True)

    with open("models/dual_tower_real.pkl", "wb") as f:
        pickle.dump(model, f)

    print(f"\n✓ Model saved to: models/dual_tower_real.pkl")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
