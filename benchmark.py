"""
benchmark.py - Measure what MQA changes during text generation (MHA vs MQA).

Three modes (run them separately):

    python benchmark.py                      # main sweep: correctness, memory, prefill, decode
    python benchmark.py --headroom           # largest batch that fits at context 2048 (MPS only)
    python benchmark.py --profile            # what one decode step does: ops, copies, memory

Common options
    --device mps|cpu    default: mps if available
    --tag run1          name for this run (run the sweep twice: --tag run1, --tag run2)

Main sweep
  1. Correctness  cached vs full-forward logits, for every decode implementation
  2. Sanity row   batch 1, context 64, MHA custom. Compared with the saved baseline for this
                  device (results/sanity_baseline_<device>.json); the first run creates it.
  3. Sweep        for every batch / context and decode implementation: prefill and decode
                  time, median with min and max. Two passes: (MHA, MQA) with variants in order,
                  then (MQA, MHA) with variants reversed. Per-pass medians are kept too.
                  Trained models: real prefill of the prompt once per setting.
                  Random-weight models (contexts > 256): the cache is zero-filled instead of
                  prefilled; the bytes read per decode step are the same, so speed is too.
  4. Slope fit    ms per decode step = a + b * cache length, per model / implementation / batch
                  (only if the cache lengths span at least 4x).
                  a = fixed cost per step, b = cost that grows with the cache.
                  b_MHA / b_MQA cannot reach 8: the attention scores (B, 8, L) cost the same
                  for both models. The script prints this ceiling next to the measured ratio.

Decode implementations (see DECODE_IMPLS in model.py)
    MHA: custom, custom_contig, sdpa (plain SDPA, the best MHA path)
    MQA: custom, custom_contig, sdpa (SDPA with enable_gqa, the "v2" path), repeat_sdpa
    Timing triangle for MQA: sdpa ~ repeat_sdpa -> enable_gqa copies K/V; sdpa ~ custom -> it does not.

Notes for interpreting the results
  - Prefill: MQA uses SDPA with enable_gqa=True, MHA plain SDPA, so prefill compares two kernels.
  - The cached K/V slice is contiguous only for MQA at batch 1 (B x n_kv_head = 1); in every other
    case the matmul gets a strided view. custom vs custom_contig shows whether that matters.

Output (results/)
    benchmark_<device>_<tag>.csv          one row per model / implementation / batch / context
    benchmark_slopes_<device>_<tag>.csv   slope fit and MHA/MQA ratios
    benchmark_env_<device>_<tag>.json     software, hardware, load, settings, sanity result
    headroom_env_* / profile_env_*        the same for the --headroom and --profile modes
"""
import os, sys, csv, json, time, argparse, platform, statistics
from datetime import datetime

import torch
from model import GPT, GPTConfig, kv_cache_bytes_per_token, DECODE_IMPLS

p = argparse.ArgumentParser()
p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu",
               choices=["mps", "cpu"])
p.add_argument("--tag", default="run1")
p.add_argument("--warmup", type=int, default=3)       # untimed runs per configuration
p.add_argument("--reps", type=int, default=10)        # timed runs per configuration and pass
p.add_argument("--n_new", type=int, default=64)       # decode steps per timed run
p.add_argument("--sanity_ref", type=float, default=None,
               help="reference tok/s for the sanity row (default: saved baseline for this device)")
p.add_argument("--strict", action="store_true", help="stop if the sanity row is >30%% off")
p.add_argument("--headroom", action="store_true", help="run the memory headroom test only")
p.add_argument("--mem_fraction", type=float, default=0.5,
               help="headroom test: share of MPS memory PyTorch may use (clean OOM instead of swapping)")
p.add_argument("--profile", action="store_true", help="profile decode steps only")
p.add_argument("--skip_random_prefill", action="store_true",
               help="do not time prefill for the random-weight (long-context) models, e.g. on CPU")
args = p.parse_args()

device = args.device
torch.manual_seed(0)
VOCAB = 16000
MB = 2 ** 20
VARIANTS = {"MHA": ["custom", "custom_contig", "sdpa"],
            "MQA": ["custom", "custom_contig", "sdpa", "repeat_sdpa"]}
os.makedirs("results", exist_ok=True)
out = lambda kind, ext: f"results/{kind}_{device}_{args.tag}.{ext}"
env_extra = {}


def sync():
    # MPS runs asynchronously; wait for all GPU work before reading the clock
    if device == "mps":
        torch.mps.synchronize()


def free_memory():
    if device == "mps":
        torch.mps.empty_cache()


def is_oom(e):
    """True for an out-of-memory error; anything else is a real bug and is raised again."""
    if "out of memory" in str(e).lower():
        return True
    raise e


def load_trained(name):
    ckpt = torch.load(f"checkpoints/{name}.pt", map_location="cpu")
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def random_model(n_kv_head, block_size=2048):
    return GPT(GPTConfig(block_size=block_size, n_kv_head=n_kv_head)).to(device).eval()


def stats(values):
    return statistics.median(values), min(values), max(values)


def slope_ceiling(config_mha, config_mqa, fused=False):
    """
    Upper bound for b_MHA / b_MQA if decode were purely memory-bandwidth bound.
    Bytes per cached position, per layer and sequence:
      K/V reads       : 2 x n_kv_head x head_dim x 4     (MHA 2048, MQA 256)
      attention scores: n_head x 4 bytes, written, read by softmax, written, read again (~4x) = 128
    The scores cost the same for both models, so the ratio stays below n_head / n_kv_head.
    A fused SDPA kernel never writes the scores to memory, so for the sdpa variants the
    ceiling is n_head / n_kv_head (fused=True).
    """
    hd = config_mha.n_embd // config_mha.n_head
    scores = 0 if fused else 4 * config_mha.n_head * 4
    kv = lambda c: 2 * c.n_kv_head * hd * 4
    return (kv(config_mha) + scores) / (kv(config_mqa) + scores)


def write_env(kind="benchmark_env"):
    """Save software, hardware and settings. Each mode has its own file (benchmark/headroom/profile)."""
    env = {"time": datetime.now().isoformat(timespec="seconds"),
           "torch": torch.__version__, "python": platform.python_version(),
           "os": platform.platform(), "macos": platform.mac_ver()[0] or None,
           "machine": platform.machine(), "device": device,
           "cpu_threads": torch.get_num_threads(),
           "settings": vars(args)}
    if device == "mps":
        env["mps_recommended_max_memory_MB"] = round(torch.mps.recommended_max_memory() / MB)
    env.update(env_extra)
    with open(out(kind, "json"), "w") as f:
        json.dump(env, f, indent=2)


# ---------------------------------------------------------------- measurements
@torch.no_grad()
def check_correctness(model, T=64):
    """Largest cached-vs-full difference for each decode implementation (should be ~1e-5)."""
    idx = torch.randint(0, VOCAB, (1, T), device=device)
    full_logits, _ = model(idx)
    result = {}
    for impl in VARIANTS["MQA" if model.config.n_kv_head == 1 else "MHA"]:
        model.set_decode_impl(impl)
        caches = model.new_cache(1, T)
        model.forward_cached(idx[:, :T // 2], caches)
        for t in range(T // 2, T):
            logits = model.forward_cached(idx[:, t:t + 1], caches)
        result[impl] = (full_logits[:, -1] - logits[:, -1]).abs().max().item()
    model.set_decode_impl("custom")
    return result


@torch.no_grad()
def time_prefill(model, B, T):
    """Seconds to process a T-token prompt for B sequences, for each timed run."""
    idx = torch.randint(0, VOCAB, (B, T), device=device)
    times = []
    for i in range(args.warmup + args.reps):
        caches = model.new_cache(B, T)                  # allocation is not timed
        sync(); t0 = time.perf_counter()
        model.forward_cached(idx, caches)
        sync(); dt = time.perf_counter() - t0
        if i >= args.warmup:
            times.append(dt)
    return times


@torch.no_grad()
def prepare_decode(model, B, T, real_prefill):
    """
    Build a cache of length T and fill the first `prefix` positions, once per setting.
    Each timed run then resets the cache length to `prefix` and decodes n_new tokens.
    """
    n_new = min(args.n_new, T // 2)
    prefix = T - n_new
    caches = model.new_cache(B, T)
    if real_prefill:
        model.forward_cached(torch.randint(0, VOCAB, (B, prefix), device=device), caches)
    else:
        for c in caches:
            c.length = prefix            # zero-filled cache: same bytes read, no prefill cost
    sync()
    return caches, prefix, n_new


@torch.no_grad()
def time_decode(model, caches, prefix, n_new, impl):
    """ms per decode step for each timed run (cache grows from prefix to prefix + n_new)."""
    model.set_decode_impl(impl)
    B = caches[0].k.size(0)
    tok = torch.randint(0, VOCAB, (B, 1), device=device)
    ms_per_step = []
    for i in range(args.warmup + args.reps):
        for c in caches:
            c.length = prefix
        sync(); t0 = time.perf_counter()
        for _ in range(n_new):
            model.forward_cached(tok, caches)
        sync(); dt = time.perf_counter() - t0
        if i >= args.warmup:
            ms_per_step.append(dt / n_new * 1000)
    model.set_decode_impl("custom")
    return ms_per_step


# ---------------------------------------------------------------- sweep
def bench(setting, models, batches, contexts, rows, real_prefill, time_prefills=True):
    ceiling = (slope_ceiling(models["MHA"].config, models["MQA"].config),
               slope_ceiling(models["MHA"].config, models["MQA"].config, fused=True))
    for T in contexts:
        for B in batches:
            prefill = {m: [] for m in models}
            decode = {(m, i): [[], []] for m in models for i in VARIANTS[m]}   # [pass 1, pass 2]
            info = {}
            skipped = False
            passes = [(list(models), False), (list(models)[::-1], True)]        # (order, reverse variants)
            for pass_i, (order, rev) in enumerate(passes):
                for m in order:
                    model = models[m]
                    try:
                        if time_prefills:
                            prefill[m] += time_prefill(model, B, T)
                    except RuntimeError as e:
                        is_oom(e)
                        free_memory()                  # prefill OOM: keep going with decode only
                    caches = None
                    try:
                        caches, prefix, n_new = prepare_decode(model, B, T, real_prefill)
                        for impl in (VARIANTS[m][::-1] if rev else VARIANTS[m]):
                            decode[(m, impl)][pass_i] += time_decode(model, caches, prefix, n_new, impl)
                        nbytes = sum(c.nbytes() for c in caches)
                        info[m] = (n_new, prefix + n_new / 2, nbytes)
                    except RuntimeError as e:
                        is_oom(e)
                        print(f"  B={B} T={T} {m}: out of memory, skipped -> {str(e).splitlines()[0][:150]}")
                        skipped = True
                    caches = None
                    free_memory()
                    if skipped:
                        break
                if skipped:
                    break
            if skipped:
                continue

            print(f"\n  B={B}  T={T}   (decode: ms per step, median [min-max] over "
                  f"{2 * args.reps} runs; pass 1 / pass 2 medians)")
            med = {}
            for (m, impl), (t1, t2) in decode.items():
                both = t1 + t2
                d_med, lo, hi = stats(both)
                med[(m, impl)] = d_med
                n_new, cache_len, nbytes = info[m]
                formula = kv_cache_bytes_per_token(models[m].config) * B * T
                p_med, p_lo, p_hi = stats(prefill[m]) if prefill[m] else ("", "", "")
                r3 = lambda x: round(x * 1000, 3) if x != "" else ""
                rows.append([setting, m, impl, B, T, round(cache_len, 1), n_new,
                             r3(p_med), r3(p_lo), r3(p_hi), round(B * T / p_med) if p_med else "",
                             round(d_med, 4), round(lo, 4), round(hi, 4),
                             round(statistics.median(t1), 4), round(statistics.median(t2), 4),
                             round(B / (d_med / 1000)), round(nbytes / MB, 3), round(formula / MB, 3),
                             nbytes == formula])
                print(f"    {m} {impl:<14} {d_med:8.3f} ms [{lo:.3f}-{hi:.3f}]  "
                      f"({statistics.median(t1):.3f} / {statistics.median(t2):.3f})  "
                      f"{B / (d_med / 1000):>9,.0f} tok/s   KV {nbytes / MB:6.1f} MB"
                      f"{'' if nbytes == formula else '  (FORMULA MISMATCH)'}")
            best_mha = min(med[("MHA", i)] for i in VARIANTS["MHA"])
            best_mqa = min(med[("MQA", i)] for i in VARIANTS["MQA"])
            pf = (f"{stats(prefill['MHA'])[0] / stats(prefill['MQA'])[0]:.2f}x"
                  if prefill["MHA"] and prefill["MQA"] else "n/a (skipped or OOM)")
            print(f"    -> MQA speed-up  custom vs custom: {med[('MHA', 'custom')] / med[('MQA', 'custom')]:.2f}x | "
                  f"best vs best: {best_mha / best_mqa:.2f}x | prefill: {pf}")
            s, c, r = med[("MQA", "sdpa")], med[("MQA", "custom")], med[("MQA", "repeat_sdpa")]
            verdict = ("closer to repeat_sdpa (looks like it copies K/V)" if abs(s - r) < abs(s - c)
                       else "closer to custom (looks like no K/V copy)")
            print(f"    -> MQA timing triangle: sdpa {s:.3f} | custom {c:.3f} | repeat_sdpa {r:.3f} ms -> sdpa is {verdict}")
            free_memory()
    return ceiling


def fit_slopes(rows, ceiling):
    """Least squares: ms per step = a + b * average cache length, per model / impl / batch."""
    groups = {}
    for r in rows:
        groups.setdefault((r[1], r[2], r[3]), []).append((r[5], r[11]))
    fits = {}
    for key, pts in groups.items():
        xs, ys = [x for x, _ in pts], [y for _, y in pts]
        if len(pts) < 3 or max(xs) < 4 * min(xs):
            continue                                       # too few points or too narrow a range
        mx, my = statistics.mean(xs), statistics.mean(ys)
        b = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x in xs)
        a = my - b * mx
        ss_tot = sum((y - my) ** 2 for y in ys)
        r2 = 1 - sum((y - (a + b * x)) ** 2 for x, y in pts) / ss_tot if ss_tot else 1.0
        fits[key] = (a, b, r2, len(pts), min(xs), max(xs))

    # Best-vs-best decode speed-up per batch and context, for the CSV
    best = {}
    for r in rows:
        k = (r[1], r[3], r[4])
        best[k] = min(best.get(k, float("inf")), r[11])

    out_rows = []
    print(f"\nSlope fit: ms per step = a + b * cache length   (b per 1,000 cached tokens)")
    print(f"Ceiling for b_MHA/b_MQA if purely bandwidth-bound: custom paths {ceiling[0]:.1f}, "
          f"fused sdpa {ceiling[1]:.1f} (see slope_ceiling)")
    print(f"  {'model':<4} {'impl':<14} {'B':>3} {'pts':>4} {'range':>11} {'a (ms)':>8} "
          f"{'b (ms/1k)':>10} {'R^2':>6} {'b_MHA/b_MQA (same impl)':>24}")
    for (m, impl, B), (a, b, r2, n, x0, x1) in sorted(fits.items()):
        ratio = ""
        if m == "MQA":
            mha_impl = impl if impl in VARIANTS["MHA"] else "sdpa"   # repeat_sdpa vs MHA sdpa
            if ("MHA", mha_impl, B) in fits and b > 0:
                ratio = round(fits[("MHA", mha_impl, B)][1] / b, 2)
        out_rows.append(["slope", m, impl, B, "", n, round(x0, 1), round(x1, 1), round(a, 4),
                         round(b * 1000, 5), round(r2, 4), ratio,
                         round(ceiling[1] if "sdpa" in impl else ceiling[0], 2)])
        print(f"  {m:<4} {impl:<14} {B:>3} {n:>4} {x0:>5.0f}-{x1:<5.0f} {a:>8.3f} "
              f"{b * 1000:>10.4f} {r2:>6.3f} {str(ratio):>24}")
    for (m, B, T), v in sorted(best.items()):
        if m == "MQA" and ("MHA", B, T) in best:
            out_rows.append(["best_vs_best_speedup", "MQA/MHA", "best", B, T, "", "", "", "", "", "",
                             round(best[("MHA", B, T)] / v, 3), ""])
    with open(out("benchmark_slopes", "csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "model", "impl", "batch", "context", "points", "cache_len_min",
                    "cache_len_max", "intercept_ms", "slope_ms_per_1k_tokens", "r2",
                    "ratio", "bandwidth_ceiling"])
        w.writerows(out_rows)


def sanity_check(model):
    base_path = f"results/sanity_baseline_{device}.json"
    caches, prefix, n_new = prepare_decode(model, 1, 64, real_prefill=True)
    time_decode(model, caches, prefix, n_new, "custom")                 # warm-up
    tok_s = 1000 / stats(time_decode(model, caches, prefix, n_new, "custom"))[0]
    ref = args.sanity_ref
    if ref is None and os.path.exists(base_path):
        ref = json.load(open(base_path))["tok_s"]
    env_extra["sanity_tok_s"] = round(tok_s)
    if ref is None:
        json.dump({"tok_s": tok_s, "time": datetime.now().isoformat(timespec="seconds")},
                  open(base_path, "w"))
        print(f"   {tok_s:,.0f} tok/s. No baseline yet: saved as {base_path} "
              f"(delete it if this run was not clean).")
        return
    off = tok_s / ref - 1
    env_extra["sanity_reference_tok_s"] = round(ref)
    print(f"   {tok_s:,.0f} tok/s (baseline {ref:,.0f}, {off:+.0%})")
    if abs(off) > 0.30:
        print("   WARNING: more than 30% away from the baseline. Is something else using the GPU/CPU?")
        if args.strict:
            sys.exit("Stopped (--strict).")


def main_sweep():
    env_extra["load_average_at_start"] = list(os.getloadavg())
    if device == "mps":
        # Fail cleanly with "out of memory" instead of paging past the recommended limit
        torch.mps.set_per_process_memory_fraction(1.0)
    print(f"Device: {device} | torch {torch.__version__} | warmup {args.warmup}, "
          f"reps {args.reps} per pass, {args.n_new} decode steps | load {os.getloadavg()[0]:.1f}")
    trained = {"MHA": load_trained("mha"), "MQA": load_trained("mqa")}

    print("\n1) Correctness: largest cached-vs-full difference per decode implementation")
    for name, model in trained.items():
        diffs = check_correctness(model)
        print(f"   {name}: " + ", ".join(f"{k} {v:.1e}" for k, v in diffs.items()))

    print("\n2) Sanity row: MHA, custom decode, batch 1, context 64")
    for m in trained.values():
        time_prefill(m, 1, 64)
    sanity_check(trained["MHA"])

    rows = []
    print("\n3) Trained models (contexts up to 256, real prefill)")
    ceiling = bench("trained", trained, batches=[1, 8, 32], contexts=[64, 128, 256],
                    rows=rows, real_prefill=True)
    del trained
    free_memory()

    print("\n3b) Random-weight models (long contexts, zero-filled cache, performance only)")
    long_models = {"MHA": random_model(8), "MQA": random_model(1)}
    bench("random", long_models, batches=[1, 8, 32], contexts=[512, 1024, 2048],
          rows=rows, real_prefill=False, time_prefills=not args.skip_random_prefill)

    with open(out("benchmark", "csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "model", "impl", "batch", "context", "cache_len_avg", "decode_steps",
                    "prefill_ms_median", "prefill_ms_min", "prefill_ms_max", "prefill_tok_s_median",
                    "decode_ms_per_step_median", "decode_ms_min", "decode_ms_max",
                    "decode_ms_median_pass1", "decode_ms_median_pass2",
                    "decode_tok_s_median", "kv_measured_MB", "kv_formula_MB", "kv_formula_matches"])
        w.writerows(rows)
    fit_slopes(rows, ceiling)
    env_extra["load_average_at_end"] = list(os.getloadavg())
    write_env()
    print(f"\nSaved: {out('benchmark', 'csv')}, {out('benchmark_slopes', 'csv')}, "
          f"{out('benchmark_env', 'json')}")


# ---------------------------------------------------------------- headroom
@torch.no_grad()
def headroom(T=2048, max_batch=8192):
    """Largest batch at context T for which the cache plus one decode step fits (binary search)."""
    if device != "mps":
        sys.exit("The headroom test is MPS only (on CPU it would swap instead of failing cleanly).")
    torch.mps.set_per_process_memory_fraction(args.mem_fraction)
    limit = torch.mps.recommended_max_memory() * args.mem_fraction
    env_extra.update({"headroom_mem_fraction": args.mem_fraction,
                      "headroom_byte_limit_MB": round(limit / MB)})
    print(f"Memory limit for PyTorch: {limit / MB:,.0f} MB "
          f"({args.mem_fraction:.0%} of {torch.mps.recommended_max_memory() / MB:,.0f} MB)")

    def fits(model, B):
        caches = None
        try:
            caches = model.new_cache(B, T)
            for c in caches:
                c.length = T - 1                     # pretend the cache is full (no huge prefill)
            model.forward_cached(torch.zeros(B, 1, dtype=torch.long, device=device), caches)
            sync()
            return True
        except RuntimeError as e:
            is_oom(e)
            return False
        finally:
            caches = None
            free_memory()

    results = []
    for name, n_kv in [("MHA", 8), ("MQA", 1)]:
        model = random_model(n_kv, block_size=T)
        per_seq = kv_cache_bytes_per_token(model.config) * T
        lo, hi = 0, 1
        while hi <= max_batch and fits(model, hi):      # doubling until the first failure
            lo, hi = hi, hi * 2
        while hi - lo > 1:                               # binary search between success and failure
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if fits(model, mid) else (lo, mid)
        print(f"  {name}: largest batch {lo:,}  (KV cache {lo * per_seq / MB:,.0f} MB, "
              f"{lo * per_seq / limit:.0%} of the limit)")
        results.append([name, T, lo, round(lo * per_seq / MB), round(limit / MB), args.mem_fraction])
        del model
        free_memory()
    path = out("headroom", "csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "context", "largest_batch", "kv_cache_MB_at_largest_batch",
                    "pytorch_memory_limit_MB", "mps_memory_fraction"])
        w.writerows(results)
    write_env("headroom_env")
    print(f"\nMQA/MHA largest-batch ratio: {results[1][2] / max(results[0][2], 1):.1f}x "
          f"(expected a little below 8: model weights and activations also use memory)")
    print(f"Saved: {path}")


# ---------------------------------------------------------------- profile
@torch.no_grad()
def profile(B=8, T=1024, steps=5):
    """
    For MHA sdpa (reference) and MQA sdpa / custom / repeat_sdpa:
      - the operations of `steps` decode steps, with input shapes of copy-like ops
      - extra memory taken by one decode step (MPS only): an expansion of the shared K/V head
        to 8 heads would add about B x 8 x T x 32 x 4 bytes x 2 (K and V) per layer
    """
    from torch.profiler import profile as torch_profile, ProfilerActivity
    hd = 32
    expand_mb = B * 8 * T * hd * 4 * 2 / MB
    lines = [f"Device {device}. A K/V expansion would be ~{expand_mb:.0f} MB per layer "
             f"(B={B}, T={T}); copy shapes like [{B}, 8, ~{T}, {hd}].\n"]
    for name, n_kv, impl in [("MHA", 8, "sdpa"), ("MQA", 1, "sdpa"),
                             ("MQA", 1, "custom"), ("MQA", 1, "repeat_sdpa")]:
        model = random_model(n_kv, block_size=T)
        model.set_decode_impl(impl)
        tok = torch.zeros(B, 1, dtype=torch.long, device=device)
        caches = model.new_cache(B, T)
        for c in caches:
            c.length = T - steps - 2
        model.forward_cached(tok, caches); sync()             # warm-up

        mem = "n/a (CPU)"
        if device == "mps":
            free_memory()
            before = torch.mps.driver_allocated_memory()
            model.forward_cached(tok, caches); sync()
            mem = f"{(torch.mps.driver_allocated_memory() - before) / MB:+.1f} MB after one step"
        else:
            model.forward_cached(tok, caches)

        with torch_profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
            for _ in range(steps):
                model.forward_cached(tok, caches)
            sync()
        table = prof.key_averages().table(sort_by="cpu_time_total", row_limit=15)
        copies = [e for e in prof.key_averages(group_by_input_shape=True)
                  if any(s in e.key for s in ("repeat", "copy", "expand", "contiguous", "cat", "clone"))]
        summary = "\n".join(f"  {e.key:<28} x{e.count:<4} shapes {e.input_shapes}" for e in copies) or "  none"
        block = (f"\n===== {name} decode, impl = {impl}, B={B}, T={T}, {steps} steps =====\n"
                 f"Extra driver memory: {mem}\n{table}\n"
                 f"Copy-like operations (with input shapes):\n{summary}\n")
        print(block)
        lines.append(block)
        caches = None
        del model
        free_memory()
    path = out("profile", "txt")
    with open(path, "w") as f:
        f.writelines(lines)
    write_env("profile_env")
    print(f"Saved: {path}")


if __name__ == "__main__":
    if args.headroom:
        headroom()
    elif args.profile:
        profile()
    else:
        main_sweep()
