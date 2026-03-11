# import pandas as pd
# import numpy as np

# df = pd.read_csv("all_real_data.csv")

# # GPU specs (FP32 peak, BW in bytes/sec)
# gpu_specs = {
#     "V100":    {"flops": 14e12, "bw": 900e9},
#     "P100":    {"flops": 10e12, "bw": 720e9},
#     "1080Ti":  {"flops": 11e12, "bw": 484e9},
#     "TitanXp": {"flops": 12e12, "bw": 547e9},
#     "M40":     {"flops": 7e12,  "bw": 288e9},
#     "MI25":    {"flops": 12e12, "bw": 484e9},
#     "VegaFE":  {"flops": 13e12, "bw": 484e9},
#     "GTX 1650":{"flops": 3e12,  "bw": 128e9},
# }

# for idx, row in df.iterrows():
#     if pd.isna(row["roofline_time_s"]):

#         if row["op"] == "matmul":
#             m = row["m"]
#             n = row["n"]
#             k = row["k"]
#             batch = row.get("batch", 1)

#             flops = 2 * batch * m * n * k
#             bytes_ = 4 * (batch*m*k + batch*k*n + batch*m*n)

#             specs = gpu_specs[row["gpu_name"]]

#             compute_time = flops / specs["flops"]
#             memory_time = bytes_ / specs["bw"]

#             roof = max(compute_time, memory_time)

#             df.at[idx, "total_flops"] = flops
#             df.at[idx, "total_bytes"] = bytes_
#             df.at[idx, "roofline_time_s"] = roof
#             df.at[idx, "correction"] = row["real_time_s"] / roof

# df.to_csv("all_real_data_fixed.csv", index=False)

# print("Fixed and saved to all_real_data_fixed.csv")
import pandas as pd

df = pd.read_csv("all_real_data.csv")

# Recompute correction safely
df["correction"] = df["real_time_s"] / df["roofline_time_s"]

# Remove broken rows
df = df.dropna(subset=["roofline_time_s", "correction"])

df.to_csv("all_real_data_fixed.csv", index=False)

print("Remaining rows:", len(df))

