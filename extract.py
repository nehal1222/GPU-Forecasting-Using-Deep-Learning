import pandas as pd
import numpy as np
from pathlib import Path

# ------------------------------------------------------------
# CHANGE THIS IF NEEDED
# ------------------------------------------------------------
DOWNLOADS = Path.home() / "Downloads"

# ------------------------------------------------------------
# GPU Specs (FP32 peak)
# ------------------------------------------------------------
GPU_SPECS = {
    "TitanXp":  {"tflops": 12.1, "mem_bw": 547.7},
    "1080Ti":   {"tflops": 11.3, "mem_bw": 484},
    "M40":      {"tflops": 7.0,  "mem_bw": 288},
    "VegaFE":   {"tflops": 13.1, "mem_bw": 483},
    "MI25":     {"tflops": 12.3, "mem_bw": 484},
}

# ------------------------------------------------------------
# Roofline Calculation
# ------------------------------------------------------------
def compute_roofline_time(M, N, K, tflops, mem_bw_gbps):
    flops = 2 * M * N * K
    bytes_moved = (M*K + K*N + M*N) * 4  # FP32

    peak_flops = tflops * 1e12
    mem_bw = mem_bw_gbps * 1e9

    compute_time = flops / peak_flops
    memory_time = bytes_moved / mem_bw

    return max(compute_time, memory_time)

def process_file(filepath, gpu_name):
    print(f"\nProcessing {filepath.name} ({gpu_name})")

    # Use header row 2 (we confirmed this works)
    df = pd.read_excel(filepath, header=2)
    df.columns = [str(c).strip().lower() for c in df.columns]

    print("Columns:", df.columns.tolist())

    if not all(col in df.columns for col in ["m", "n", "k"]):
        raise ValueError("M/N/K columns not found")

    specs = GPU_SPECS[gpu_name]

    # Keep only numeric rows
    df = df[["m", "n", "k"]].copy()
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna()

    print("Numeric rows detected:", len(df))

    # Compute roofline
    df["gpu_name"] = gpu_name
    df["roofline_time_s"] = df.apply(
        lambda r: compute_roofline_time(
            int(r["m"]),
            int(r["n"]),
            int(r["k"]),
            specs["tflops"],
            specs["mem_bw"],
        ),
        axis=1
    )

    print("✓ Valid rows:", len(df))

    return df


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():

    files = {
        "DeepBench_NV_TitanXp.xlsx": "TitanXp",
        "DeepBench_NV_1080Ti.xlsx": "1080Ti",
        "DeepBench_NV_M40.xlsx": "M40",
        "DeepBench_AMD_VegaFE.xlsx": "VegaFE",
        "DeepBench_AMD_MI25.xlsx": "MI25",
    }

    all_data = []

    for filename, gpu in files.items():
        filepath = DOWNLOADS / filename

        if filepath.exists():
            df = process_file(filepath, gpu)
            all_data.append(df)
        else:
            print(f"File not found: {filepath}")

    final_df = pd.concat(all_data, ignore_index=True)

    output_path = DOWNLOADS / "deepbench_with_roofline.csv"
    final_df.to_csv(output_path, index=False)

    print("\nSaved:", output_path)
    print("Total rows:", len(final_df))


if __name__ == "__main__":
    main()
