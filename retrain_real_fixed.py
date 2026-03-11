"""
Real Data Retrainer - FIXED VERSION
====================================
Trains on 100% real measurements with proper NaN handling.
"""
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

from physics_engine import compute_workload, compute_hardware_features, compute_roofline, GPU_PRESETS
from dataset_generator import build_feature_vector
from ml_model import DualTowerModel

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("TRAINING ON 100% REAL DATA")
    print("="*60)
    
    df = pd.read_csv(args.data)
    print(f"\n✓ Loaded {len(df)} measurements")
    
    # Check for NaN
    if df.isnull().any().any():
        print("\n⚠ Found NaN values, cleaning...")
        df = df.dropna(subset=['gpu_name', 'op', 'real_time_s'])
        print(f"  After cleaning: {len(df)} measurements")
    
    if args.report:
        print(f"\nGPU breakdown:")
        print(df['gpu_name'].value_counts())
        print(f"\nOperator breakdown:")
        print(df['op'].value_counts())
    
    # Build features
    X_list, y_list, skipped = [], [], 0
    
    for idx, row in df.iterrows():
        try:
            # Get GPU spec
            gpu_name = row['gpu_name']
            hw = None
            
            # Try exact match first
            if gpu_name in GPU_PRESETS:
                hw = GPU_PRESETS[gpu_name]
            else:
                # Try partial match
                for preset_id, preset_hw in GPU_PRESETS.items():
                    if gpu_name.lower() in preset_hw.name.lower() or preset_hw.name.lower() in gpu_name.lower():
                        hw = preset_hw
                        break
            
            if hw is None:
                skipped += 1
                if skipped <= 3:
                    print(f"  ⚠ GPU '{gpu_name}' not in presets, skipping")
                continue
            
            # Build config from row
            cfg = {}
            op = row['op']
            
            # Map columns to config based on operator type
            if op == 'matmul':
                cfg = {
                    'batch': int(row.get('batch', 1)),
                    'm': int(row.get('m', 1024)),
                    'n': int(row.get('n', 1024)),
                    'k': int(row.get('k', 1024)),
                }
            elif op == 'attention':
                cfg = {
                    'batch': int(row.get('batch', 1)),
                    'heads': int(row.get('heads', 12)),
                    'seq': int(row.get('seq', 512)),
                    'dim': int(row.get('dim', 64)),
                }
            elif op == 'conv2d':
                cfg = {
                    'batch': int(row.get('batch', 1)),
                    'ic': int(row.get('ic', 64)),
                    'oc': int(row.get('oc', 64)),
                    'h': int(row.get('h', 32)),
                    'w': int(row.get('w', 32)),
                    'kh': int(row.get('kh', 3)),
                    'kw': int(row.get('kw', 3)),
                }
            elif op == 'linear':
                cfg = {
                    'batch': int(row.get('batch', 1)),
                    'seq': int(row.get('seq', 1)),
                    'in_feat': int(row.get('in_feat', 768)),
                    'out_feat': int(row.get('out_feat', 3072)),
                }
            elif op == 'layer_norm':
                cfg = {
                    'batch': int(row.get('batch', 1)),
                    'seq': int(row.get('seq', 512)),
                    'hidden': int(row.get('hidden', 768)),
                }
            else:
                skipped += 1
                continue
            
            # Check config validity
            if all(v == 0 for v in cfg.values() if isinstance(v, int)):
                skipped += 1
                continue
            
            # Compute physics
            dtype = row.get('dtype', 'fp32')
            workload = compute_workload(op, cfg, dtype=dtype)
            hw_feats = compute_hardware_features(hw)
            roofline = compute_roofline(workload, hw)
            
            # Build feature vector
            x = build_feature_vector(workload, hw, hw_feats, roofline)
            
            # Check for NaN in features
            if np.any(np.isnan(x)) or np.any(np.isinf(x)):
                skipped += 1
                continue
            
            # Correction = real_time / roofline_time
            real_time = float(row['real_time_s'])
            if real_time <= 0 or roofline.t_roofline <= 0:
                skipped += 1
                continue
            
            correction = real_time / roofline.t_roofline
            
            # Sanity check: correction should be > 0.1 and < 1000
            if not (0.1 < correction < 1000):
                skipped += 1
                continue
            
            # Check for NaN in correction
            if np.isnan(correction) or np.isinf(correction):
                skipped += 1
                continue
            
            X_list.append(x)
            y_list.append(correction)
            
        except Exception as e:
            skipped += 1
            if skipped <= 5:
                print(f"  ✗ Row {idx}: {e}")
    
    if len(X_list) == 0:
        print("\n✗ No valid samples! Check your data and GPU presets.")
        return
    
    X = np.vstack(X_list).astype(np.float32)
    y = np.array(y_list, dtype=np.float32)
    
    # Final NaN check
    if np.any(np.isnan(X)) or np.any(np.isnan(y)):
        print("\n✗ NaN found in features/targets after building!")
        print(f"  NaN in X: {np.isnan(X).sum()}")
        print(f"  NaN in y: {np.isnan(y).sum()}")
        return
    
    print(f"\n✓ Built {len(X)} valid samples (skipped {skipped})")
    print(f"  Correction range: {y.min():.2f}x - {y.max():.2f}x")
    print(f"  Correction mean: {y.mean():.2f}x")
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42
    )
    print(f"\n  Train: {len(X_train)}")
    print(f"  Test:  {len(X_test)}")
    
    # Train
    print("\n  Training model...")
    model = DualTowerModel(max_iter=500)
    model.fit(X_train, y_train, verbose=True)
    
    # Evaluate
    metrics = model.score(X_test, y_test)
    
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"  Test MAPE:      {metrics['mape_pct']:.2f}%")
    print(f"  Median error:   {metrics['median_pct_error']:.2f}%")
    print(f"  Within 10%:     {metrics['within_10pct']:.1f}%")
    print(f"  Within 20%:     {metrics['within_20pct']:.1f}%")
    print(f"  R²:             {metrics['r2']:.4f}")
    
    # Save
    import pickle
    Path("models").mkdir(exist_ok=True)
    with open("models/dual_tower_real.pkl", "wb") as f:
        pickle.dump(model, f)
    
    print(f"\n✓ Model saved to: models/dual_tower_real.pkl")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
