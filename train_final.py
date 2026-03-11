"""
Final Real Data Trainer - Handles DeepBench MatMul Format
===========================================================
"""
import sys
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split

from physics_engine import compute_workload, compute_hardware_features, compute_roofline, GPU_PRESETS
from dataset_generator import build_feature_vector
from ml_model import DualTowerModel

def safe_int(value, default=0):
    """Safely convert to int, handling NaN."""
    if pd.isna(value) or value == '' or value == 0:
        return default
    try:
        return int(float(value))
    except:
        return default

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--report', action='store_true')
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("TRAINING ON 100% REAL DATA - DEEPBENCH OPTIMIZED")
    print("="*60)
    
    df = pd.read_csv(args.data)
    print(f"\n✓ Loaded {len(df)} measurements")
    
    # Drop rows where critical columns are NaN
    df = df.dropna(subset=['gpu_name', 'op', 'real_time_s'])
    print(f"  After NaN cleaning: {len(df)} measurements")
    
    if args.report:
        print(f"\nGPU breakdown:")
        print(df['gpu_name'].value_counts())
        print(f"\nOperator breakdown:")
        print(df['op'].value_counts())
    
    # Build features
    X_list, y_list, skipped = [], [], 0
    real_time_list = []
    roofline_time_list = []
    skip_reasons = {}
    
    for idx, row in df.iterrows():
        try:
            # Get GPU spec
            gpu_name = str(row['gpu_name']).strip()
            hw = None
            
            # Map to closest preset
            gpu_mapping = {
                'GTX 1650': 'RTX3080',  # Use RTX3080 as proxy
                'V100': 'V100_32GB',
                'P100': 'V100_32GB',
                '1080Ti': 'RTX3090',
                'TitanXp': 'RTX3090',
                'M40': 'V100_32GB',
                'MI25': 'AMD_MI250X',
                'VegaFE': 'AMD_MI250X',
            }
            
            preset_name = gpu_mapping.get(gpu_name, gpu_name)
            if preset_name in GPU_PRESETS:
                hw = GPU_PRESETS[preset_name]
            elif f"{preset_name}_32GB" in GPU_PRESETS:
                hw = GPU_PRESETS[f"{preset_name}_32GB"]
            
            if hw is None:
                skip_reasons['Unknown GPU'] = skip_reasons.get('Unknown GPU', 0) + 1
                skipped += 1
                continue
            
            # Build config based on operator
            op = str(row['op']).strip().lower()
            cfg = {}
            
            if op == 'matmul':
                # DeepBench matmul format
                batch = safe_int(row.get('batch'), 1)
                m = safe_int(row.get('m'), 0)
                n = safe_int(row.get('n'), 0)
                k = safe_int(row.get('k'), 0)
                
                # Skip if dimensions are invalid
                if m == 0 or n == 0 or k == 0:
                    skip_reasons['Invalid dimensions'] = skip_reasons.get('Invalid dimensions', 0) + 1
                    skipped += 1
                    continue
                
                cfg = {'batch': batch, 'm': m, 'n': n, 'k': k}
                
            elif op == 'attention':
                batch = safe_int(row.get('batch'), 1)
                heads = safe_int(row.get('heads'), 12)
                seq = safe_int(row.get('seq'), 512)
                dim = safe_int(row.get('dim'), 64)
                
                if seq == 0 or dim == 0:
                    skip_reasons['Invalid attention dims'] = skip_reasons.get('Invalid attention dims', 0) + 1
                    skipped += 1
                    continue
                
                cfg = {'batch': batch, 'heads': heads, 'seq': seq, 'dim': dim}
                
            elif op == 'conv2d':
                batch = safe_int(row.get('batch'), 1)
                ic = safe_int(row.get('ic'), 64)
                oc = safe_int(row.get('oc'), 64)
                h = safe_int(row.get('h'), 32)
                w = safe_int(row.get('w'), 32)
                kh = safe_int(row.get('kh'), 3)
                kw = safe_int(row.get('kw'), 3)
                
                if h == 0 or w == 0:
                    skip_reasons['Invalid conv dims'] = skip_reasons.get('Invalid conv dims', 0) + 1
                    skipped += 1
                    continue
                
                cfg = {'batch': batch, 'ic': ic, 'oc': oc, 'h': h, 'w': w, 'kh': kh, 'kw': kw}
                
            elif op == 'linear':
                batch = safe_int(row.get('batch'), 1)
                seq = safe_int(row.get('seq'), 1)
                in_feat = safe_int(row.get('in_feat'), 768)
                out_feat = safe_int(row.get('out_feat'), 3072)
                
                if in_feat == 0 or out_feat == 0:
                    skip_reasons['Invalid linear dims'] = skip_reasons.get('Invalid linear dims', 0) + 1
                    skipped += 1
                    continue
                
                cfg = {'batch': batch, 'seq': seq, 'in_feat': in_feat, 'out_feat': out_feat}
                
            elif op == 'layer_norm':
                batch = safe_int(row.get('batch'), 1)
                seq = safe_int(row.get('seq'), 512)
                hidden = safe_int(row.get('hidden'), 768)
                
                if hidden == 0:
                    skip_reasons['Invalid ln dims'] = skip_reasons.get('Invalid ln dims', 0) + 1
                    skipped += 1
                    continue
                
                cfg = {'batch': batch, 'seq': seq, 'hidden': hidden}
                
            elif op == 'embedding':
                vocab = safe_int(row.get('vocab'), 50257)
                batch = safe_int(row.get('batch'), 1)
                seq = safe_int(row.get('seq'), 512)
                dim = safe_int(row.get('dim'), 768)
                
                cfg = {'vocab': vocab, 'batch': batch, 'seq': seq, 'dim': dim}
            else:
                skip_reasons[f'Unknown op: {op}'] = skip_reasons.get(f'Unknown op: {op}', 0) + 1
                skipped += 1
                continue
            
            # Compute physics
            dtype = str(row.get('dtype', 'fp32')).strip()
            workload = compute_workload(op, cfg, dtype=dtype)
            hw_feats = compute_hardware_features(hw)
            roofline = compute_roofline(workload, hw)
            
            # Build features
            x = build_feature_vector(workload, hw, hw_feats, roofline)
            
            # Check for NaN/Inf in features
            if np.any(np.isnan(x)) or np.any(np.isinf(x)):
                skip_reasons['NaN in features'] = skip_reasons.get('NaN in features', 0) + 1
                skipped += 1
                continue
            
            # Correction factor
            real_time = float(row['real_time_s'])
            if real_time <= 0 or roofline.t_roofline <= 0:
                skip_reasons['Invalid time'] = skip_reasons.get('Invalid time', 0) + 1
                skipped += 1
                continue
            
            correction = real_time / roofline.t_roofline
            
            # Sanity check
            if not (0.1 < correction < 100):
                skip_reasons['Correction out of range'] = skip_reasons.get('Correction out of range', 0) + 1
                skipped += 1
                continue
            
            if np.isnan(correction) or np.isinf(correction):
                skip_reasons['NaN correction'] = skip_reasons.get('NaN correction', 0) + 1
                skipped += 1
                continue
            
            X_list.append(x)
            y_list.append(correction)
            real_time_list.append(real_time)
            roofline_time_list.append(roofline.t_roofline)
            
        except Exception as e:
            skip_reasons[f'Exception: {str(e)[:30]}'] = skip_reasons.get(f'Exception: {str(e)[:30]}', 0) + 1
            skipped += 1
    
    if len(X_list) == 0:
        print("\n✗ No valid samples!")
        print("\nSkip reasons:")
        for reason, count in sorted(skip_reasons.items(), key=lambda x: -x[1]):
            print(f"  {reason}: {count}")
        return
    X = np.vstack(X_list).astype(np.float32)
    y = np.array(y_list, dtype=np.float32)
    real_times = np.array(real_time_list, dtype=np.float32)
    roofline_times = np.array(roofline_time_list, dtype=np.float32)
        
    print(f"\n✓ Built {len(X)} valid samples (skipped {skipped})")
    
    if skipped > 100 and args.report:
        print(f"\nTop skip reasons:")
        for reason, count in sorted(skip_reasons.items(), key=lambda x: -x[1])[:5]:
            print(f"  {reason}: {count}")
    
    print(f"\n  Correction range: {y.min():.2f}x - {y.max():.2f}x")
    print(f"  Correction mean: {y.mean():.2f}x")
    print(f"  Correction median: {np.median(y):.2f}x")
    
    # Split
    if len(X) < 30:
        print("\n⚠ Too few samples for reliable training (need 30+)")
        print("  Try using real_data_perfect.csv with 622 measurements")
        return
    X_train, X_test, y_train, y_test, rt_train, rt_test, rf_train, rf_test = train_test_split(
        X, y, real_times, roofline_times,
        test_size=0.15, random_state=42
    )
    print(f"\n  Train: {len(X_train)}")
    print(f"  Test:  {len(X_test)}")
    
    # Train
    print("\n  Training model...")
    model = DualTowerModel(max_iter=500)
    model.fit(X_train, y_train, verbose=True)
    
    # Evaluate
    # Evaluate
        # ================= EVALUATE =================
    y_pred = model.predict(X_test)

    # Convert correction → real execution time
    predicted_times = y_pred * rf_test
    actual_times = rt_test

    # Percentage errors
    errors_pct = np.abs(predicted_times - actual_times) / actual_times * 100

    mape = errors_pct.mean()
    median_err = np.median(errors_pct)
    p90_err = np.percentile(errors_pct, 90)

    within_5 = (errors_pct < 5).mean() * 100
    within_10 = (errors_pct < 10).mean() * 100
    within_20 = (errors_pct < 20).mean() * 100

    r2 = 1 - np.sum((predicted_times - actual_times)**2) / np.sum((actual_times - actual_times.mean())**2)

    # ================= SHOW SAMPLE TIMES =================
    print("\nSample Predictions (Actual vs Predicted Time in seconds):")

    for i in range(min(10, len(actual_times))):
        print(f"Actual: {actual_times[i]:.6f} s | "
            f"Predicted: {predicted_times[i]:.6f} s | "
            f"Error: {errors_pct[i]:.2f}%")

    # ================= RESULTS =================
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"  Test MAPE:      {mape:.2f}%")
    print(f"  Median error:   {median_err:.2f}%")
    print(f"  P90 error:      {p90_err:.2f}%")
    print(f"  Within 5%:      {within_5:.1f}%")
    print(f"  Within 10%:     {within_10:.1f}%")
    print(f"  Within 20%:     {within_20:.1f}%")
    print(f"  R²:             {r2:.4f}")
    # Save
    import pickle
    Path("models").mkdir(exist_ok=True)
    with open("models/dual_tower_real.pkl", "wb") as f:
        pickle.dump(model, f)
    
    print(f"\n✓ Model saved to: models/dual_tower_real.pkl")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
