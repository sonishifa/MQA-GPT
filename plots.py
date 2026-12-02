import os, csv

import numpy as np
import matplotlib
matplotlib.use("Agg")                    # no window, only files
import matplotlib.pyplot as plt
from model import GPTConfig, kv_cache_bytes_per_token

OUT = "results/plots"
os.makedirs(OUT, exist_ok=True)

# Colour-blind safe colours, one per model (same everywhere)
COLORS = {"MHA": "#2a78d6", "MQA": "#eb6834", "MQA param-matched": "#1baf7a"}
RUNS = {"MHA": ["mha", "mha_s42", "mha_s7"],
        "MQA": ["mqa", "mqa_s42", "mqa_s7"],
        "MQA param-matched": ["mqa_pm", "mqa_pm_s42", "mqa_pm_s7"]}

plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e3df",
                     "grid.linewidth": 0.6, "legend.frameon": False})


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png")
    plt.close(fig)
    print(f"saved {OUT}/{name}.png")


def val_curve(run):
    """Steps and validation losses from one training log."""
    rows = [r for r in read_csv(f"results/{run}_log.csv") if r["val_loss"]]
    return np.array([int(r["step"]) for r in rows]), np.array([float(r["val_loss"]) for r in rows])


# ---------------------------------------------------------------- a. validation loss vs step
fig, ax = plt.subplots(figsize=(7, 4.2))
inset = ax.inset_axes([0.5, 0.42, 0.45, 0.3])   # zoom on the last 500 steps
for model, runs in RUNS.items():
    steps, _ = val_curve(runs[0])
    losses = np.array([val_curve(r)[1] for r in runs])
    for a, keep in [(ax, steps >= 0), (inset, steps >= 1000)]:
        a.plot(steps[keep], losses.mean(0)[keep], color=COLORS[model], lw=2,
               label=f"{model} (mean of 3 seeds)")
        a.fill_between(steps[keep], losses.min(0)[keep], losses.max(0)[keep],
                       color=COLORS[model], alpha=0.2, lw=0)
ax.set_ylim(4.3, 6.6)                    # step 0 (loss ~9.7) is cut off so the end is readable
ax.set_xlabel("training step (65,536 tokens per step)")
ax.set_ylabel("validation loss")
ax.set_title("Validation loss during training (shaded: min-max over seeds)")
ax.legend()
inset.set_title("steps 1000-1500", fontsize=8)
inset.tick_params(labelsize=7)
save(fig, "a_val_loss")

# ---------------------------------------------------------------- d. KV cache size and headroom
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.8), gridspec_kw={"width_ratios": [1.4, 1]})
contexts = np.array([64, 128, 256, 512, 1024, 2048])
for model, kv_heads in [("MHA", 8), ("MQA", 1)]:
    per_token = kv_cache_bytes_per_token(GPTConfig(n_kv_head=kv_heads))
    ax1.plot(contexts, per_token * 8 * contexts / 2 ** 20, color=COLORS[model], lw=2, marker="o", ms=5,
             label=f"{model}: {per_token:,} bytes per token")
ax1.set_xscale("log", base=2)
ax1.set_xticks(contexts, [str(c) for c in contexts])
ax1.set_xlabel("context length (tokens)")
ax1.set_ylabel("KV cache (MB), batch 8, fp32")
ax1.set_title("KV-cache size (formula = measured)")
ax1.legend()
head = {r["model"]: int(r["largest_batch"]) for r in read_csv("results/headroom_mps_run1.csv")}
bars = ax2.bar(["MHA", "MQA"], [head["MHA"], head["MQA"]], width=0.55,
               color=[COLORS["MHA"], COLORS["MQA"]])
for b, v in zip(bars, [head["MHA"], head["MQA"]]):
    ax2.text(b.get_x() + b.get_width() / 2, v + 20, f"{v:,}", ha="center")
ax2.set_ylabel("largest batch that fits")
ax2.set_ylim(0, 1550)
ax2.set_title("Largest batch, context 2048\n(6 GB PyTorch limit, MPS)")
ax2.grid(axis="x", visible=False)
save(fig, "d_kv_cache")

# ---------------------------------------------------------------- f. speed-up heatmap
bench = [r for r in read_csv("results/benchmark_mps_run1.csv") if r.get("impl", "custom") == "custom"]
ms = {(r["model"], int(r["batch"]), int(r["context"])): float(r["decode_ms_per_step_median"]) for r in bench}
batches, ctxs = [1, 8, 32], [64, 128, 256, 512, 1024, 2048]
grid = np.array([[ms[("MHA", b, t)] / ms[("MQA", b, t)] for t in ctxs] for b in batches])
fig, ax = plt.subplots(figsize=(7, 3))
im = ax.imshow(grid, cmap="Blues", vmin=0.8, vmax=2.6, aspect="auto")
for i in range(len(batches)):
    for j in range(len(ctxs)):
        v = grid[i, j]
        ax.text(j, i, f"{v:.2f}x", ha="center", va="center", color="white" if v > 1.8 else "#0b0b0b")
ax.set_xticks(range(len(ctxs)), ctxs)
ax.set_yticks(range(len(batches)), batches)
ax.set_xlabel("context length (tokens)")
ax.set_ylabel("batch size")
ax.set_title("MQA decode speed-up over MHA (MHA time / MQA time), MPS")
ax.grid(False)
fig.colorbar(im, ax=ax, label="speed-up")
save(fig, "f_speedup_heatmap")
