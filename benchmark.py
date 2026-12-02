import csv, sys, time, argparse, statistics

import torch
from model import GPT, GPTConfig, kv_cache_bytes_per_token, load_checkpoint

p = argparse.ArgumentParser()
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu",
               choices=["mps", "cpu"])
p.add_argument("--tag", default="run1")
p.add_argument("--warmup", type=int, default=3)      # untimed runs per setting
p.add_argument("--reps", type=int, default=10)       # timed runs per setting
p.add_argument("--n_new", type=int, default=64)      # decode steps per timed run
p.add_argument("--headroom", action="store_true", help="run the memory headroom test only")
p.add_argument("--mem_fraction", type=float, default=0.5, help="headroom: share of MPS memory PyTorch may use")
args = p.parse_args()

device = args.device
torch.manual_seed(0)
VOCAB, MB = 16000, 2 ** 20
out = lambda kind: f"results/{kind}_{device}_{args.tag}.csv"


def sync():
    if device == "mps":                  # MPS runs asynchronously: wait before reading the clock
        torch.mps.synchronize()


def random_model(n_kv_head, block_size=2048):
    return GPT(GPTConfig(block_size=block_size, n_kv_head=n_kv_head)).to(device).eval()


@torch.no_grad()
def check_correctness(model, T=64):
    """Largest difference between cached and full-forward logits (should be ~1e-5)."""
    idx = torch.randint(0, VOCAB, (1, T), device=device)
    full_logits, _ = model(idx)
    caches = model.new_cache(1, T)
    model.forward_cached(idx[:, :T // 2], caches)                 # prefill half the tokens
    for t in range(T // 2, T):
        logits = model.forward_cached(idx[:, t:t + 1], caches)    # decode the rest one by one
    return (full_logits[:, -1] - logits[:, -1]).abs().max().item()


@torch.no_grad()
def time_decode(model, B, T, real_prefill):
    """Median ms per decode step while the cache grows from T - n_new to T."""
    n_new = min(args.n_new, T // 2)
    prefix = T - n_new
    caches = model.new_cache(B, T)
    if real_prefill:
        model.forward_cached(torch.randint(0, VOCAB, (B, prefix), device=device), caches)
    tok = torch.randint(0, VOCAB, (B, 1), device=device)
    times = []
    for i in range(args.warmup + args.reps):
        for c in caches:
            c.length = prefix                                     # restart from the same cache length
        sync(); t0 = time.perf_counter()
        for _ in range(n_new):
            model.forward_cached(tok, caches)
        sync()
        if i >= args.warmup:
            times.append((time.perf_counter() - t0) / n_new * 1000)
    kv_mb = sum(c.nbytes() for c in caches) / MB
    return statistics.median(times), prefix + n_new / 2, kv_mb


def fit_slopes(rows):
    """Least squares fit of ms per step = a + b * cache length, per model and batch."""
    # Upper bound for b_MHA / b_MQA: bytes per cached token and layer = K/V reads + attention scores
    # (8 heads x 4 bytes, ~4 memory passes = 128 bytes, the same for both models)
    ceiling = (2 * 8 * 32 * 4 + 128) / (2 * 1 * 32 * 4 + 128)
    fits = {}
    for m in ("MHA", "MQA"):
        for B in sorted({r["batch"] for r in rows}):
            pts = [(r["cache_len_avg"], r["decode_ms_per_step_median"])
                   for r in rows if r["model"] == m and r["batch"] == B]
            xs, ys = zip(*pts)
            mx, my = statistics.mean(xs), statistics.mean(ys)
            b = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x in xs)
            fits[(m, B)] = (my - b * mx, b)
    print(f"\n3) Slope fit: ms per step = a + b * cache length   "
          f"(b_MHA/b_MQA cannot exceed {ceiling:.1f})")
    with open(out("benchmark_slopes"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "model", "batch", "intercept_ms", "slope_ms_per_1k_tokens", "ratio"])
        for (m, B), (a, b) in fits.items():
            ratio = round(fits[("MHA", B)][1] / b, 2) if m == "MQA" and b > 0 else ""
            w.writerow(["slope", m, B, round(a, 4), round(b * 1000, 5), ratio])
            print(f"   {m} batch {B:>2}: a = {a:.3f} ms, b = {b * 1000:.4f} ms per 1k tokens"
                  + (f"   b_MHA/b_MQA = {ratio}" if ratio else ""))


def main():
    trained = {"MHA": load_checkpoint("mha", device), "MQA": load_checkpoint("mqa", device)}
    print("1) Correctness: largest cached-vs-full logit difference")
    for name, model in trained.items():
        print(f"   {name}: {check_correctness(model):.1e}")

    print(f"\n2) Decode speed on {device} (median ms per step over {args.reps} runs)")
    long = {"MHA": random_model(8), "MQA": random_model(1)}
    rows = []
    for T in [64, 128, 256, 512, 1024, 2048]:
        models = trained if T <= 256 else long
        for B in [1, 8, 32]:
            ms, kv = {}, {}
            for m, model in models.items():
                ms[m], cache_len, kv[m] = time_decode(model, B, T, real_prefill=(T <= 256))
                formula_mb = kv_cache_bytes_per_token(model.config) * B * T / MB
                assert abs(kv[m] - formula_mb) < 1e-9, "KV cache size does not match the formula"
                rows.append({"model": m, "batch": B, "context": T, "cache_len_avg": cache_len,
                             "decode_ms_per_step_median": round(ms[m], 4),
                             "decode_tok_s": round(B / ms[m] * 1000), "kv_cache_MB": round(kv[m], 3)})
            print(f"   B={B:>2} T={T:>4}   MHA {ms['MHA']:6.3f} ms   MQA {ms['MQA']:6.3f} ms   "
                  f"speed-up {ms['MHA'] / ms['MQA']:.2f}x   KV cache {kv['MHA']:6.1f} vs {kv['MQA']:5.1f} MB")

    with open(out("benchmark"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    fit_slopes(rows)
    print(f"\nSaved: {out('benchmark')}, {out('benchmark_slopes')}")


@torch.no_grad()
def headroom(T=2048):
    """Largest batch at context T for which a full cache plus one decode step fits (binary search)."""
    if device != "mps":
        sys.exit("The headroom test is MPS only (on CPU it would swap instead of failing cleanly).")
    torch.mps.set_per_process_memory_fraction(args.mem_fraction)
    limit_mb = torch.mps.recommended_max_memory() * args.mem_fraction / MB
    print(f"Memory limit for PyTorch: {limit_mb:,.0f} MB")

    def fits(model, B):
        caches = None
        try:
            caches = model.new_cache(B, T)
            for c in caches:
                c.length = T - 1                                  # pretend the cache is full
            model.forward_cached(torch.zeros(B, 1, dtype=torch.long, device=device), caches)
            sync()
            return True
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            return False
        finally:
            caches = None
            torch.mps.empty_cache()

    largest = {}
    for name, n_kv in [("MHA", 8), ("MQA", 1)]:
        model = random_model(n_kv, block_size=T)
        lo, hi = 0, 1
        while fits(model, hi):                                    # double until the first failure
            lo, hi = hi, hi * 2
        while hi - lo > 1:                                        # then binary search
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if fits(model, mid) else (lo, mid)
        largest[name] = lo
        print(f"   {name}: largest batch {lo:,} "
              f"(KV cache {lo * kv_cache_bytes_per_token(model.config) * T / MB:,.0f} MB)")
        del model
    with open(out("headroom"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "context", "largest_batch", "pytorch_memory_limit_MB"])
        w.writerows([[m, T, b, round(limit_mb)] for m, b in largest.items()])
    print(f"MQA/MHA ratio: {largest['MQA'] / max(largest['MHA'], 1):.1f}x   Saved: {out('headroom')}")


if __name__ == "__main__":
    headroom() if args.headroom else main()
