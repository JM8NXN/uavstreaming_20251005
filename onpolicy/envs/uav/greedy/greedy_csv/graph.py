import os
import pandas as pd
import matplotlib.pyplot as plt

# ==== ここを自分のCSVに置き換え ====
csv_paths = [
    "greedy_csv/ts_miami_eta0.75_error_cdf.csv",
    "greedy_csv/es_miami_eta0.75_error_cdf.csv",
    "greedy_csv/sweep_miami_eta0.75_error_cdf.csv",
]

# 凡例名（未指定ならファイル名を使う）
labels = [
    "TS",
    "ES",
    "SWEEP",
]

# 重い場合は間引き（0なら間引きなし）
downsample_target = 8000  # 例: 8000点に間引く（必要なければ 0）

# PDF保存したいなら True
save_pdf = True
pdf_path = "figures/error_cdf_overlay.pdf"
# ===================================

def read_cdf_csv(path: str, downsample_target: int = 0) -> pd.DataFrame:
    df = pd.read_csv(path)
    if not {"error", "cdf"}.issubset(df.columns):
        raise ValueError(f"{path} must have columns: error, cdf")

    # 念のためソート（あなたの生成CSVは既にソート済みだが安全策）
    df = df.sort_values("error", kind="mergesort").reset_index(drop=True)

    if downsample_target and len(df) > downsample_target:
        step = max(len(df) // downsample_target, 1)
        df = df.iloc[::step].reset_index(drop=True)

    return df

# --- plot ---
fig, ax = plt.subplots()

for i, path in enumerate(csv_paths):
    df = read_cdf_csv(path, downsample_target=downsample_target)
    label = labels[i] if (labels and i < len(labels)) else os.path.basename(path)
    ax.plot(df["error"].to_numpy(), df["cdf"].to_numpy(), label=label)

ax.set_xlabel("Prediction error (pred - real) [bps]")
ax.set_ylabel("CDF")
ax.grid(True)
ax.legend()

fig.tight_layout()

if save_pdf:
    os.makedirs(os.path.dirname(pdf_path) or ".", exist_ok=True)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.02)

plt.show()