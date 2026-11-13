"""
plots.py - Make all figures for the README from the files in results/.

    python plots.py          # writes PNGs to results/plots/

Needs: the training logs (results/*_log.csv), results/headroom_mps_run1.csv,
results/benchmark_mps_run1.csv, results/benchmark_slopes_mps_run1.csv and
results/head_similarity.csv (written by inspect_mqa.py).
"""
import os, csv

import numpy as np
import matplotlib
matplotlib.use("Agg")                    # no window, only files
import matplotlib.pyplot as plt

OUT = "results/plots"
os.makedirs(OUT, exist_ok=True)

# Colour-blind safe colours, one per model (same everywhere)
COLORS = {"MHA": "#2a78d6", "MQA": "#eb6834", "MQA param-matched": "#1baf7a", "random init": "#8a8986"}
RUNS = {"MHA": ["mha", "mha_s42", "mha_s7"],
        "MQA": ["mqa", "mqa_s42", "mqa_s7"],
        "MQA param-matched": ["mqa_pm", "mqa_pm_s42", "mqa_pm_s7"]}
SEEDS = [1337, 42, 7]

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
for model, runs in RUNS.items():
    steps, _ = val_curve(runs[0])
    losses = np.array([val_curve(r)[1] for r in runs])
    ax.plot(steps, losses.mean(0), color=COLORS[model], lw=2, label=f"{model} (mean of 3 seeds)")
    ax.fill_between(steps, losses.min(0), losses.max(0), color=COLORS[model], alpha=0.2, lw=0)
ax.set_ylim(4.3, 6.6)                    # step 0 (loss ~9.7) is cut off so the end is readable
ax.set_xlabel("training step (65,536 tokens per step)")
ax.set_ylabel("validation loss")
ax.set_title("Validation loss during training (shaded: min-max over seeds)")
ax.legend()
inset = ax.inset_axes([0.5, 0.42, 0.45, 0.3])   # zoom on the last 500 steps
for model, runs in RUNS.items():
    steps, _ = val_curve(runs[0])
    losses = np.array([val_curve(r)[1] for r in runs])
    keep = steps >= 1000
    inset.plot(steps[keep], losses.mean(0)[keep], color=COLORS[model], lw=2)
    inset.fill_between(steps[keep], losses.min(0)[keep], losses.max(0)[keep], color=COLORS[model], alpha=0.2, lw=0)
inset.set_title("steps 1000-1500", fontsize=8)
inset.tick_params(labelsize=7)
save(fig, "a_val_loss")

# ---------------------------------------------------------------- b. MQA - MHA gap vs step
fig, ax = plt.subplots(figsize=(7, 3.8))
gaps = []
for seed, mha, mqa in zip(SEEDS, RUNS["MHA"], RUNS["MQA"]):
    steps, l_mha = val_curve(mha)
    gap = val_curve(mqa)[1] - l_mha
    gaps.append(gap)
    ax.plot(steps, gap, color=COLORS["MQA"], lw=1, alpha=0.45, marker="o", ms=3)
ax.plot(steps, np.mean(gaps, 0), color=COLORS["MQA"], lw=2.2, label="mean of 3 seeds")
ax.plot([], [], color=COLORS["MQA"], lw=1, alpha=0.45, marker="o", ms=3, label="single seed")
ax.axhline(0, color="#52514e", lw=0.8)
ax.set_xlabel("training step")
ax.set_ylabel("MQA loss - MHA loss")
ax.set_title("Validation-loss gap, same seed (positive = MQA worse)")
ax.legend(loc="upper left")
save(fig, "b_gap")

# ---------------------------------------------------------------- c. final loss bars
final = {"MHA": [4.4368, 4.4447, 4.4289], "MQA": [4.4971, 4.4932, 4.4908],     # eval_ckpt.py
         "MQA param-matched": [4.4864, 4.4663, 4.4908]}
fig, ax = plt.subplots(figsize=(6, 4))
for i, (model, vals) in enumerate(final.items()):
    ax.bar(i, np.mean(vals), width=0.55, color=COLORS[model], alpha=0.85)
    ax.scatter([i - 0.1, i, i + 0.1], vals, color="#0b0b0b", s=18, zorder=3)
    ax.text(i, max(vals) + 0.006, f"{np.mean(vals):.3f} ± {np.std(vals, ddof=1):.3f}",
            ha="center", fontsize=9)
ax.scatter([], [], color="#0b0b0b", s=18, label="single seed")
ax.set_xticks(range(3), [m.replace(" ", "\n") for m in final])
ax.set_ylim(4.40, 4.53)                  # zoomed: the differences are small
ax.set_ylabel("final validation loss (y axis does not start at 0)")
ax.set_title("Final validation loss, 3 seeds")
ax.legend(loc="upper left")
save(fig, "c_final_loss")

# ---------------------------------------------------------------- d. KV cache size and headroom
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.8), gridspec_kw={"width_ratios": [1.4, 1]})
contexts = np.array([64, 128, 256, 512, 1024, 2048])
for model, kv_heads in [("MHA", 8), ("MQA", 1)]:
    per_token = 6 * 2 * kv_heads * 32 * 4                  # layers x (K,V) x heads x head_dim x 4 bytes
    mb = per_token * 8 * contexts / 2 ** 20                # batch 8
    ax1.plot(contexts, mb, color=COLORS[model], lw=2, marker="o", ms=5,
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

# ---------------------------------------------------------------- e. decode time vs cache length
bench = [r for r in read_csv("results/benchmark_mps_run1.csv") if r["impl"] == "custom"]
slopes = {(r["model"], int(r["batch"])): (float(r["intercept_ms"]), float(r["slope_ms_per_1k_tokens"]) / 1000)
          for r in read_csv("results/benchmark_slopes_mps_run1.csv")
          if r["kind"] == "slope" and r["impl"] == "custom"}
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=False)
for ax, B in zip(axes, [1, 8, 32]):
    for model in ["MHA", "MQA"]:
        pts = sorted((float(r["cache_len_avg"]), float(r["decode_ms_per_step_median"]))
                     for r in bench if r["model"] == model and int(r["batch"]) == B)
        x, y = np.array(pts).T
        ax.plot(x, y, "o", color=COLORS[model], ms=6, label=f"{model} measured")
        a, b = slopes[(model, B)]
        xs = np.linspace(0, 2100, 50)
        ax.plot(xs, a + b * xs, color=COLORS[model], lw=1.5, ls="--", label=f"{model} fit")
    ax.set_title(f"batch {B}")
    ax.set_xlabel("cache length (tokens)")
    ax.set_ylim(bottom=0)
axes[0].set_ylabel("ms per decode step (median)")
axes[0].legend(fontsize=8)
fig.suptitle("Decode time vs cache length, Apple M4 GPU (MPS), same decode code for both models")
save(fig, "e_decode_slope")

# ---------------------------------------------------------------- f. speed-up heatmap
batches, ctxs = [1, 8, 32], [64, 128, 256, 512, 1024, 2048]
ms = {(r["model"], int(r["batch"]), int(r["context"])): float(r["decode_ms_per_step_median"]) for r in bench}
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

# ---------------------------------------------------------------- g. head similarity
hs = read_csv("results/head_similarity.csv")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
for model in ["MHA", "MQA", "MQA param-matched"]:
    per_run = {}
    for r in hs:
        if r["group"] == model:
            per_run.setdefault(r["run"], []).append(float(r["cosine_similarity"]))
    vals = np.array(list(per_run.values()))                 # (3 seeds, 6 layers)
    ax1.plot(range(6), vals.mean(0), color=COLORS[model], lw=2, marker="o", ms=5, label=model)
    ax1.fill_between(range(6), vals.min(0), vals.max(0), color=COLORS[model], alpha=0.15, lw=0)
ax1.set_xlabel("layer")
ax1.set_ylabel("mean pairwise cosine similarity\nof head attention maps")
ax1.set_title("Head similarity per layer (shaded: min-max over seeds)")
ax1.legend(fontsize=8)
groups = ["random init", "MHA", "MQA", "MQA param-matched"]
for i, g in enumerate(groups):
    runs = {}
    for r in hs:
        if r["group"] == g:
            runs.setdefault(r["run"], []).append(float(r["cosine_similarity"]))
    avgs = [np.mean(v) for v in runs.values()]
    ax2.bar(i, np.mean(avgs), width=0.6, color=COLORS[g], alpha=0.85)
    ax2.scatter(i + np.linspace(-0.1, 0.1, len(avgs)), avgs, color="#0b0b0b", s=14, zorder=3)
    ax2.text(i, max(avgs) + 0.03, f"{np.mean(avgs):.2f}", ha="center", fontsize=9)
ax2.set_xticks(range(4), ["random\ninit", "MHA", "MQA", "MQA\nparam-\nmatched"])
ax2.set_ylim(0, 1.08)
ax2.set_ylabel("average over layers (1 = identical heads)")
ax2.set_title("Average head similarity")
ax2.grid(axis="x", visible=False)
save(fig, "g_head_similarity")
