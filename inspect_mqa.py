"""
inspect_mqa.py - Show, with real tensors, what MQA changes compared with MHA.

  1. Settings and parameter counts
  2. Shapes of Q, K and V inside one attention layer
  3. Which key/value head each query head uses (proof that MQA shares one K/V head)
  4. KV-cache memory per token: formula vs actual cache tensors
  5. Trained models: do the 8 heads still attend differently when they share K/V?

Parts 1-4 need no training. Part 5 uses all 9 checkpoints (3 models x 3 seeds) and writes
results/head_similarity.csv (used by plots.py).

    python inspect_mqa.py
"""
import os
import math

import numpy as np
import torch
from torch.nn import functional as F
from model import GPT, GPTConfig, kv_cache_bytes_per_token

torch.manual_seed(0)
torch.set_grad_enabled(False)   # inspection only, no training


def section(title):
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


def table(headers, rows):
    widths = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
    line = lambda r: "  ".join(str(x).ljust(w) for x, w in zip(r, widths))
    print(line(headers))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print(line(r))


def n_params(module):
    return sum(p.numel() for p in module.parameters())


models = {"MHA": GPT(GPTConfig(n_kv_head=8)).eval(),
          "MQA": GPT(GPTConfig(n_kv_head=1)).eval()}

# ----------------------------------------------------------------------
section("1. Settings and parameter counts")
rows = []
for label, getter in [
    ("query heads",               lambda m, a: a.n_head),
    ("key/value heads",           lambda m, a: a.n_kv_head),
    ("head dimension",            lambda m, a: a.head_dim),
    ("query heads per K/V head",  lambda m, a: a.n_head // a.n_kv_head),
    ("q_proj weight shape",       lambda m, a: tuple(a.q_proj.weight.shape)),
    ("kv_proj weight shape",      lambda m, a: tuple(a.kv_proj.weight.shape)),
    ("q_proj params",             lambda m, a: f"{n_params(a.q_proj):,}"),
    ("kv_proj params",            lambda m, a: f"{n_params(a.kv_proj):,}"),
    ("attention params / layer",  lambda m, a: f"{n_params(a):,}"),
    ("total model params",        lambda m, a: f"{n_params(m):,}"),
]:
    rows.append([label] + [getter(m, m.transformer.h[0].attn) for m in models.values()])
table(["", "MHA", "MQA"], rows)
print("\nOnly the key/value projection changes: MHA makes 8 K + 8 V heads (512 outputs),"
      "\nMQA makes 1 K + 1 V head (64 outputs). Queries are identical in both.")

# ----------------------------------------------------------------------
section("2. Shapes inside one attention layer (batch 1, 10 tokens)")
x = torch.randn(1, 10, 256)
shapes = {}
for name, m in models.items():
    q, k, v = m.transformer.h[0].attn.project_qkv(x)
    shapes[name] = (q, k, v)
table(["tensor", "MHA", "MQA", "meaning"], [
    ["Q", tuple(shapes["MHA"][0].shape), tuple(shapes["MQA"][0].shape), "(batch, heads, tokens, head_dim)"],
    ["K", tuple(shapes["MHA"][1].shape), tuple(shapes["MQA"][1].shape), "(batch, kv_heads, tokens, head_dim)"],
    ["V", tuple(shapes["MHA"][2].shape), tuple(shapes["MQA"][2].shape), "(batch, kv_heads, tokens, head_dim)"],
])

# ----------------------------------------------------------------------
section("3. Which K/V head does each query head use?")
for name, m in models.items():
    attn = m.transformer.h[0].attn
    q, k, v = shapes[name]
    group = attn.n_head // attn.n_kv_head
    kv_index = [h // group for h in range(attn.n_head)]          # K/V head used by query head h
    keys_per_head = [k[:, i] for i in kv_index]
    distinct_k = len({j for j in range(attn.n_head)
                      if not any(torch.equal(keys_per_head[j], keys_per_head[i]) for i in range(j))})
    distinct_q = len({j for j in range(attn.n_head)
                      if not any(torch.equal(q[:, j], q[:, i]) for i in range(j))})
    print(f"{name}: query heads 0-7 use K/V heads {kv_index}")
    print(f"     different queries: {distinct_q} of 8 | different keys: {distinct_k} of 8")

    # Check that PyTorch's attention (used in model.py) equals a manual computation
    # in which the shared K/V head is repeated for every query head.
    k_full = k.repeat_interleave(group, dim=1)                      # (1, 8, T, hd)
    v_full = v.repeat_interleave(group, dim=1)
    scores = q @ k_full.transpose(-2, -1) / math.sqrt(attn.head_dim)
    causal = torch.ones(10, 10, dtype=torch.bool).tril()
    manual = scores.masked_fill(~causal, float("-inf")).softmax(-1) @ v_full
    sdpa = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                          enable_gqa=(attn.n_kv_head != attn.n_head))
    print(f"     model attention vs manual computation: max difference {(manual - sdpa).abs().max():.1e}\n")
print("In MQA every query head is different, but all of them read the SAME keys and values.")

# ----------------------------------------------------------------------
section("4. KV-cache memory (fp32)")
hd = 256 // 8
for name, m in models.items():
    kv = m.config.n_kv_head
    print(f"{name}: 6 layers x 2 (K,V) x {kv} heads x {hd} dims x 4 bytes = "
          f"{kv_cache_bytes_per_token(m.config):,} bytes per token")
rows = []
for B, T in [(1, 256), (8, 256), (32, 256), (8, 2048)]:
    row = [B, T]
    for m in models.values():
        caches = m.new_cache(B, T)
        measured = sum(c.nbytes() for c in caches)
        formula = kv_cache_bytes_per_token(m.config) * B * T
        row.append(f"{measured / 2**20:.2f} MB" + (" (= formula)" if measured == formula else " (MISMATCH)"))
    rows.append(row)
table(["batch", "tokens", "MHA cache", "MQA cache"], rows)
print("\nMQA stores 1 key/value head instead of 8, so its cache is exactly 8x smaller.")

# ----------------------------------------------------------------------
section("5. Trained models: do the heads still look at different tokens?")


@torch.no_grad()
def attention_maps(model, idx):
    """Attention weights of every layer, each of shape (B, n_head, T, T)."""
    T = idx.size(1)
    x = model.transformer.wte(idx) + model.transformer.wpe(torch.arange(T))
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    maps = []
    for block in model.transformer.h:
        q, k, v = block.attn.project_qkv(block.ln_1(x))
        # MQA: k has 1 head; broadcasting shares it with all 8 query heads
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.size(-1))
        maps.append(scores.masked_fill(~causal, float("-inf")).softmax(-1))
        x = block(x)
    return maps


def head_similarity(att):
    """Average cosine similarity between the attention patterns of every pair of heads.
    1.0 = all heads look at exactly the same tokens; lower = more different heads."""
    H = att.size(1)
    flat = F.normalize(att.transpose(0, 1).reshape(H, -1), dim=1)
    sim = flat @ flat.T
    return sim[~torch.eye(H, dtype=torch.bool)].mean().item()


def head_divergence(att):
    """Average Jensen-Shannon divergence (in nats, max ln 2 = 0.69) between the attention
    distributions of every pair of heads, per query position. 0 = identical heads."""
    H = att.size(1)
    p = att.transpose(0, 1).reshape(H, -1, att.size(-1)).clamp_min(1e-12)   # (H, rows, T)
    total, pairs = 0.0, 0
    for i in range(H):
        for j in range(i + 1, H):
            m = 0.5 * (p[i] + p[j])
            kl_i = (p[i] * (p[i].log() - m.log())).sum(-1)
            kl_j = (p[j] * (p[j].log() - m.log())).sum(-1)
            total += (0.5 * kl_i + 0.5 * kl_j).mean().item()
            pairs += 1
    return total / pairs


def load_model(name):
    if name.startswith("init"):                     # untrained model: the starting point
        torch.manual_seed(1337)
        return GPT(GPTConfig(n_kv_head=8 if name == "init_mha" else 1)).eval()
    ckpt = torch.load(f"checkpoints/{name}.pt", map_location="cpu")
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.eval()


GROUPS = {"MHA": ["mha", "mha_s42", "mha_s7"],
          "MQA": ["mqa", "mqa_s42", "mqa_s7"],
          "MQA param-matched": ["mqa_pm", "mqa_pm_s42", "mqa_pm_s7"],
          "random init": ["init_mha", "init_mqa"]}
needed = [f"checkpoints/{n}.pt" for g in GROUPS.values() for n in g if not n.startswith("init")]
missing = [p for p in needed + ["data/val.bin"] if not os.path.exists(p)]
if missing:
    print("Skipped: missing " + ", ".join(missing))
else:
    tokens = np.memmap("data/val.bin", dtype=np.uint16, mode="r")
    B, T = 16, 128
    idx = torch.from_numpy(tokens[:B * T].astype(np.int64)).view(B, T)   # 2,048 real validation tokens

    # Per run: cosine similarity and JS divergence for each of the 6 layers
    sims, divs = {}, {}
    for runs in GROUPS.values():
        for name in runs:
            maps = attention_maps(load_model(name), idx)
            sims[name] = [head_similarity(a) for a in maps]
            divs[name] = [head_divergence(a) for a in maps]

    rows = [[n] + [f"{v:.3f}" for v in sims[n]] + [f"{np.mean(sims[n]):.3f}", f"{np.mean(divs[n]):.3f}"]
            for runs in GROUPS.values() for n in runs]
    table(["run"] + [f"L{i}" for i in range(6)] + ["avg sim", "avg JS"], rows)

    print("\nMean +/- std across seeds (sim: higher = heads more alike; JS: higher = heads more different)")
    rows = []
    for g, runs in GROUPS.items():
        s = [np.mean(sims[n]) for n in runs]
        d = [np.mean(divs[n]) for n in runs]
        rows.append([g, len(runs), f"{np.mean(s):.3f} +/- {np.std(s, ddof=1):.3f}",
                     f"{np.mean(d):.3f} +/- {np.std(d, ddof=1):.3f}"])
    table(["model", "runs", "avg cosine similarity", "avg JS divergence"], rows)

    # Does every MQA seed have more alike heads than every MHA seed?
    mha_avg = [np.mean(sims[n]) for n in GROUPS["MHA"]]
    mqa_avg = [np.mean(sims[n]) for n in GROUPS["MQA"]]
    mha_js = [np.mean(divs[n]) for n in GROUPS["MHA"]]
    mqa_js = [np.mean(divs[n]) for n in GROUPS["MQA"]]
    print(f"\nEvery MQA seed more similar than every MHA seed: {min(mqa_avg) > max(mha_avg)} (cosine), "
          f"{max(mqa_js) < min(mha_js)} (JS)")

    # Is the per-layer pattern the same in every seed?
    print("Per layer, is MQA more similar than MHA in all three seed pairs?")
    consistent = []
    for layer in range(6):
        diffs = [sims[q][layer] - sims[h][layer] for q, h in zip(GROUPS["MQA"], GROUPS["MHA"])]
        same = all(d > 0 for d in diffs) or all(d < 0 for d in diffs)
        consistent.append(same)
        print(f"   layer {layer}: MQA - MHA = " + ", ".join(f"{d:+.3f}" for d in diffs)
              + ("" if same else "   <- sign differs between seeds"))
    most_alike = {g: [int(np.argmax(sims[n])) for n in GROUPS[g]] for g in ("MHA", "MQA")}
    print(f"Layer with the most alike heads, per seed: MHA {most_alike['MHA']}, MQA {most_alike['MQA']}")

    with open("results/head_similarity.csv", "w") as f:
        f.write("group,run,layer,cosine_similarity,js_divergence\n")
        for g, runs in GROUPS.items():
            for n in runs:
                for layer in range(6):
                    f.write(f"{g},{n},{layer},{sims[n][layer]:.4f},{divs[n][layer]:.4f}\n")
    print("\nSaved: results/head_similarity.csv")
    print("Even with one shared K/V head, MQA heads can attend differently because each"
          "\nhead has its own query. Higher similarity means the heads have become more alike.")
