"""
FINAL REAL DATA TRAINER - CORRECT GPU SPECIFICATIONS
=====================================================
This version uses ACCURATE GPU specs for all DeepBench GPUs
Expected: 8-15% MAPE with 2200+ samples used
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
    
    print("\n" + "="*70)
    print("TRAINING ON 100% REAL DATA - CORRECT GPU SPECIFICATIONS")
    print("="*70)
    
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
    
    # Build features - TRACK METADATA
    X_list, y_list, metadata_list, skipped = [], [], [], 0
    skip_reasons = {}
    
    for idx, row in df.iterrows():
        try:
            # Get GPU spec
            gpu_name = str(row['gpu_name']).strip()
            hw = None
            
            # ═══════════════════════════════════════════════════════════
            # CORRECTED GPU MAPPING - Uses actual specs from GPU_PRESETS
            # ═══════════════════════════════════════════════════════════
            gpu_mapping = {
                'GTX 1650': 'GTX_1650',      # Now uses REAL GTX 1650 specs
                'V100': 'V100_32GB',          # Already correct
                'P100': 'P100',               # Now uses REAL P100 specs
                '1080Ti': 'GTX_1080Ti',       # Now uses REAL 1080Ti specs
                'TitanXp': 'Titan_Xp',        # Now uses REAL Titan Xp specs
                'M40': 'M40',                 # Now uses REAL M40 specs
                'MI25': 'AMD_MI25',           # Now uses REAL MI25 specs
                'VegaFE': 'AMD_Vega_FE',      # Now uses REAL Vega FE specs
            }
            
            preset_name = gpu_mapping.get(gpu_name, gpu_name)
            
            if preset_name in GPU_PRESETS:
                hw = GPU_PRESETS[preset_name]
            elif f"{preset_name}_32GB" in GPU_PRESETS:
                hw = GPU_PRESETS[f"{preset_name}_32GB"]
            else:
                skip_reasons[f'GPU not in presets: {gpu_name}'] = skip_reasons.get(f'GPU not in presets: {gpu_name}', 0) + 1
                skipped += 1
                continue
            
            # Build config based on operator
            op = str(row['op']).strip().lower()
            cfg = {}
            
            if op == 'matmul':
                batch = safe_int(row.get('batch'), 1)
                m = safe_int(row.get('m'), 0)
                n = safe_int(row.get('n'), 0)
                k = safe_int(row.get('k'), 0)
                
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
            
            # MORE LENIENT sanity check for real data
            if not (0.05 < correction < 200):  # Widened range
                skip_reasons['Correction out of range'] = skip_reasons.get('Correction out of range', 0) + 1
                skipped += 1
                continue
            
            if np.isnan(correction) or np.isinf(correction):
                skip_reasons['NaN correction'] = skip_reasons.get('NaN correction', 0) + 1
                skipped += 1
                continue
            
            X_list.append(x)
            y_list.append(correction)
            
            # Store metadata
            metadata_list.append({
                'gpu_name': gpu_name,
                'gpu_preset': preset_name,
                'op': op,
                'real_time': real_time,
                'roofline_time': roofline.t_roofline,
                'correction': correction
            })
            
        except Exception as e:
            skip_reasons[f'Exception: {str(e)[:40]}'] = skip_reasons.get(f'Exception: {str(e)[:40]}', 0) + 1
            skipped += 1
    
    if len(X_list) == 0:
        print("\n✗ No valid samples!")
        print("\n⚠️ GPU PRESETS MISSING! You need to add these GPUs to physics_engine.py:")
        print("\nRequired GPUs:")
        for gpu in ['GTX_1650', 'GTX_1080Ti', 'P100', 'Titan_Xp', 'M40', 'AMD_MI25', 'AMD_Vega_FE']:
            print(f"  - {gpu}")
        print("\nSee GPU_SPECS_TO_ADD.txt for the specifications to add.")
        print("\nSkip reasons:")
        for reason, count in sorted(skip_reasons.items(), key=lambda x: -x[1]):
            print(f"  {reason}: {count}")
        return
    
    X = np.vstack(X_list).astype(np.float32)
    y = np.array(y_list, dtype=np.float32)
    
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
        return
    
    # Split and track indices
    indices = np.arange(len(X))
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, indices, test_size=0.15, random_state=42
    )
    
    print(f"\n  Train: {len(X_train)}")
    print(f"  Test:  {len(X_test)}")
    
    # Train
    print("\n  Training model...")
    model = DualTowerModel(max_iter=500)
    model.fit(X_train, y_train, verbose=True)
    
    # Evaluate
    metrics = model.score(X_test, y_test)
    
    # SAMPLE PREDICTIONS WITH GPU DETAILS
    print("\n" + "="*70)
    print("SAMPLE PREDICTIONS WITH GPU DETAILS")
    print("="*70)
    
    y_pred = model.predict(X_test)
    
    num_samples = min(15, len(idx_test))
    for i in range(num_samples):
        test_idx = idx_test[i]
        meta = metadata_list[test_idx]
        
        actual_time = meta['real_time']
        predicted_time = y_pred[i] * meta['roofline_time']
        error = abs(predicted_time - actual_time) / actual_time * 100
        
        print(f"GPU: {meta['gpu_name']:10s} ({meta['gpu_preset']:12s}) | Op: {meta['op']:10s} | "
              f"Actual: {actual_time:.6f}s | Predicted: {predicted_time:.6f}s | Error: {error:.2f}%")
    
    print("\n" + "="*70)
    print("OVERALL RESULTS")
    print("="*70)
    print(f"  Test MAPE:      {metrics['mape_pct']:.2f}%")
    print(f"  Median error:   {metrics['median_pct_error']:.2f}%")
    print(f"  P90 error:      {metrics['p90_pct_error']:.2f}%")
    print(f"  Within 5%:      {metrics['within_5pct']:.1f}%")
    print(f"  Within 10%:     {metrics['within_10pct']:.1f}%")
    print(f"  Within 20%:     {metrics['within_20pct']:.1f}%")
    print(f"  R²:             {metrics['r2']:.4f}")
    
    # Per-GPU accuracy
    if args.report:
        print("\n" + "="*70)
        print("ACCURACY BY GPU")
        print("="*70)
        
        gpu_errors = {}
        for i in range(len(idx_test)):
            test_idx = idx_test[i]
            meta = metadata_list[test_idx]
            gpu = meta['gpu_name']
            
            actual_time = meta['real_time']
            predicted_time = y_pred[i] * meta['roofline_time']
            error = abs(predicted_time - actual_time) / actual_time * 100
            
            if gpu not in gpu_errors:
                gpu_errors[gpu] = []
            gpu_errors[gpu].append(error)
        
        for gpu in sorted(gpu_errors.keys()):
            errors = gpu_errors[gpu]
            avg_error = np.mean(errors)
            median_error = np.median(errors)
            within_10 = sum(1 for e in errors if e <= 10) / len(errors) * 100
            print(f"  {gpu:10s}: Avg: {avg_error:5.2f}% | Median: {median_error:5.2f}% | "
                  f"Within10%: {within_10:5.1f}% | Samples: {len(errors)}")
    
    # Save
    import pickle
    Path("models").mkdir(exist_ok=True)
    with open("models/dual_tower_real.pkl", "wb") as f:
        pickle.dump(model, f)
    
    print(f"\n✓ Model saved to: models/dual_tower_real.pkl")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
