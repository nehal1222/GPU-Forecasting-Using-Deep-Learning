# import pandas as pd
# from pathlib import Path
# import os

# print("="*60)
# print("DATA CONVERTER")
# print("="*60)

# results = []

# # ══════════════════════════════════════════════════════════════════════════
# # 1. GTX 1650 (already correct format)
# # ══════════════════════════════════════════════════════════════════════════
# print("\n1. GTX 1650...")
# df = pd.read_csv('gtx1650.csv')
# df['gpu_name'] = 'GTX 1650'
# print(f"   ✓ {len(df)} measurements")
# results.append(df)

# # ══════════════════════════════════════════════════════════════════════════
# # 2. Colab T4 (already correct format, just combine)
# # ══════════════════════════════════════════════════════════════════════════
# print("\n2. Colab T4...")
# for i in [1, 2, 3]:
#           try:
#                     df = pd.read_csv(f'colab_t4_{i}.csv')
#                     df['gpu_name'] = 'V100'  # Add this line - use V100 instead of Tesla T4        print(f"   ✓ T4 run {i}: {len(df)} measurements")
#                     results.append(df)
#           except:
#                     pass

# # ══════════════════════════════════════════════════════════════════════════
# # 3. DeepBench P100
# # ══════════════════════════════════════════════════════════════════════════
# print("\n3. DeepBench P100...")
# try:
#     df_db = pd.read_excel('DeepBench_NV_P100.xlsx', sheet_name=0)
#     print(f"   Columns: {list(df_db.columns)[:5]}...")
    
#     # DeepBench has columns like: kernel, m, n, k, batch, time_ms
#     # Convert to our format
#     df_converted = pd.DataFrame()
    
#     # Map kernel name to our op types
#     if 'kernel' in df_db.columns or 'Kernel' in df_db.columns:
#         kernel_col = 'kernel' if 'kernel' in df_db.columns else 'Kernel'
        
#         # Convert kernel names
#         df_db['op'] = 'matmul'  # Most DeepBench kernels are matmul
        
#         # Find time column
#         time_col = [c for c in df_db.columns if 'time' in c.lower()][0]
        
#         df_converted['gpu_name'] = 'P100'
#         df_converted['op'] = df_db['op']
#         df_converted['real_time_s'] = df_db[time_col] / 1000  # ms to s
#         df_converted['source'] = 'deepbench'
#         df_converted['dtype'] = 'fp32'
        
#         # Copy dimension columns
#         for col in ['batch', 'm', 'n', 'k', 'B', 'M', 'N', 'K']:
#             if col in df_db.columns:
#                 df_converted[col.lower()] = df_db[col]
        
#         print(f"   ✓ {len(df_converted)} measurements")
#         results.append(df_converted)
# except Exception as e:
#     print(f"   ✗ Error: {e}")

# # ══════════════════════════════════════════════════════════════════════════
# # 4. DeepBench V100
# # ══════════════════════════════════════════════════════════════════════════
# print("\n4. DeepBench V100...")
# try:
#     df_db = pd.read_excel('DeepBench_NV_V100.xlsx', sheet_name=0)
    
#     df_converted = pd.DataFrame()
#     time_col = [c for c in df_db.columns if 'time' in c.lower()][0]
    
#     df_converted['gpu_name'] = 'V100'
#     df_converted['op'] = 'matmul'
#     df_converted['real_time_s'] = df_db[time_col] / 1000
#     df_converted['source'] = 'deepbench'
#     df_converted['dtype'] = 'fp32'
    
#     for col in ['batch', 'm', 'n', 'k', 'B', 'M', 'N', 'K']:
#         if col in df_db.columns:
#             df_converted[col.lower()] = df_db[col]
    
#     print(f"   ✓ {len(df_converted)} measurements")
#     results.append(df_converted)
# except Exception as e:
#     print(f"   ✗ Error: {e}")

# # ══════════════════════════════════════════════════════════════════════════
# # 5. MLPerf
# # ══════════════════════════════════════════════════════════════════════════
# print("\n5. MLPerf...")
# try:
#     df_ml = pd.read_csv('mlperf.csv')
#     print(f"   Columns: {list(df_ml.columns)[:5]}...")
#     print(f"   (Skipping for now - need to manually extract)")
# except Exception as e:
#     print(f"   ✗ Not found or error: {e}")

# # ══════════════════════════════════════════════════════════════════════════
# # COMBINE ALL
# # ══════════════════════════════════════════════════════════════════════════
# combined = pd.concat(results, ignore_index=True)

# # Fill NaN for missing columns
# for col in combined.columns:
#     if combined[col].dtype in ['float64', 'int64']:
#         combined[col] = combined[col].fillna(0)

# combined.to_csv('all_real_data.csv', index=False)

# print("\n" + "="*60)
# print(f"✓ COMBINED: {len(combined)} measurements")
# print(f"  Saved to: all_real_data.csv")
# print("\n  Breakdown:")
# print(combined.groupby('gpu_name').size())
# print("\n" + "="*60)
# print("\nNext step:")
# print("  python retrain_real.py --data all_real_data.csv --report")

import pandas as pd

print("="*60)
print("DATA CONVERTER - FINAL FIXED VERSION")
print("="*60)

results = []

# ============================================================
# 1. GTX 1650
# ============================================================
print("\n1. GTX 1650...")
df = pd.read_csv("gtx1650.csv")
df["gpu_name"] = "GTX 1650"
print(f"   ✓ {len(df)} measurements")
results.append(df)


# ============================================================
# 2. Colab Runs
# ============================================================
print("\n2. Colab Runs...")
for i in [1, 2, 3]:
    try:
        df = pd.read_csv(f"colab_t4_{i}.csv")
        df["gpu_name"] = "V100"
        print(f"   ✓ Run {i}: {len(df)} measurements")
        results.append(df)
    except:
        pass


# ============================================================
# 3. DeepBench Loader (ALL GPUs)
# ============================================================
def load_deepbench(filename, gpu_name):
    try:
        print(f"\nLoading {gpu_name}...")

        df = pd.read_excel(filename, header=2)

        # Based on your sheet preview:
        # Column positions:
        # 2 -> M
        # 3 -> N
        # 4 -> K
        # 8 -> Time (msec)

        df = df.iloc[:, [2, 3, 4, 8]]
        df.columns = ["m", "n", "k", "time_ms"]

        # Drop rows where m/n/k are not numeric
        df = df[pd.to_numeric(df["m"], errors="coerce").notnull()]
        df = df[pd.to_numeric(df["n"], errors="coerce").notnull()]
        df = df[pd.to_numeric(df["k"], errors="coerce").notnull()]

        df["m"] = df["m"].astype(int)
        df["n"] = df["n"].astype(int)
        df["k"] = df["k"].astype(int)
        df["time_ms"] = df["time_ms"].astype(float)

        out = pd.DataFrame({
            "gpu_name": gpu_name,
            "op": "matmul",
            "m": df["m"],
            "n": df["n"],
            "k": df["k"],
            "real_time_s": df["time_ms"] / 1000.0,
            "dtype": "fp32",
            "source": "deepbench"
        })

        print(f"   ✓ {len(out)} measurements")
        return out

    except Exception as e:
        print(f"   ✗ Error: {e}")
        return None

# DeepBench Files
deepbench_files = {
    "DeepBench_NV_P100.xlsx": "P100",
    "DeepBench_NV_V100.xlsx": "V100",
    "DeepBench_NV_TitanXp.xlsx": "TitanXp",
    "DeepBench_NV_1080Ti.xlsx": "1080Ti",
    "DeepBench_NV_M40.xlsx": "M40",
    "DeepBench_AMD_MI25.xlsx": "MI25",
    "DeepBench_AMD_VegaFE.xlsx": "VegaFE",
}

for file, gpu in deepbench_files.items():
    df = load_deepbench(file, gpu)
    if df is not None:
        results.append(df)


# ============================================================
# Combine Everything
# ============================================================

combined = pd.concat(results, ignore_index=True)

combined.to_csv("all_real_data.csv", index=False)

print("\n" + "="*60)
print(f"✓ TOTAL MEASUREMENTS: {len(combined)}")
print("\nGPU Breakdown:")
print(combined.groupby("gpu_name").size())
print("="*60)

print("\nNext step:")
print("  python retrain_real.py --data all_real_data.csv --report")
