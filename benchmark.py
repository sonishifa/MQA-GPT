# benchmark.py  -  KV cache correctness, KV memory, prefill & decode speed (MHA vs MQA)
import os, csv, time, statistics
import torch
from model import GPT, GPTConfig

device = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0)
WARMUP, REPS, N_NEW = 2, 5, 32      # warmup runs, timed repeats, decode me kitne naye tokens


def sync():
    if device == "mps":
        torch.mps.synchronize()


def load_trained(name):
    ckpt = torch.load(f"checkpoints/{name}.pt", map_location=device)
    m = GPT(GPTConfig(**ckpt["config"])).to(device)
    m.load_state_dict(ckpt["model"])
    return m.eval()


def random_model(n_kv, block_size=2048):
    # Lambe context ke liye: speed/memory weights pe depend nahi karti
    return GPT(GPTConfig(block_size=block_size, n_kv_head=n_kv)).to(device).eval()


def cache_bytes(caches):
    return sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in caches)


def formula_bytes(cfg, B, T, bytes_per=4):
    head_dim = cfg.n_embd // cfg.n_head
    # layers x (K + V) x kv_heads x head_dim x tokens x batch x bytes
    return cfg.n_layer * 2 * cfg.n_kv_head * head_dim * T * B * bytes_per


@torch.no_grad()
def check_correctness(model):
    """Cache wala output == bina cache wala output? (max difference ~0 hona chahiye)"""
    idx = torch.randint(0, 16000, (1, 64), device=device)
    full_logits, _ = model(idx)
    _, caches = model.forward_cached(idx[:, :32])
    for t in range(32, 64):
        logits, caches = model.forward_cached(idx[:, t:t + 1], caches, start_pos=t)
    return (full_logits[:, -1, :] - logits[:, -1, :]).abs().max().item()


@torch.no_grad()
def time_prefill(model, B, T):
    idx = torch.randint(0, 16000, (B, T), device=device)
    for _ in range(WARMUP):
        model.forward_cached(idx); sync()
    times = []
    for _ in range(REPS):
        sync(); t0 = time.perf_counter()
        model.forward_cached(idx)
        sync(); times.append(time.perf_counter() - t0)
    return B * T / statistics.mean(times)


@torch.no_grad()
def time_decode(model, B, T):
    prefix = T - N_NEW                       # pehle (T-32) tokens prefill, phir 32 ek-ek karke
    idx = torch.randint(0, 16000, (B, prefix), device=device)
    tok = torch.randint(0, 16000, (B, 1), device=device)

    def run():
        _, caches = model.forward_cached(idx)
        sync(); t0 = time.perf_counter()
        for i in range(N_NEW):
            _, caches = model.forward_cached(tok, caches, start_pos=prefix + i)
        sync()
        return time.perf_counter() - t0, caches

    for _ in range(WARMUP):
        run()
    times, caches = [], None
    for _ in range(REPS):
        dt, caches = run(); times.append(dt)
    return B * N_NEW / statistics.mean(times), cache_bytes(caches)


rows = []

def bench(setting, models, batches, contexts):
    for T in contexts:
        for B in batches:
            for name, m in models.items():
                try:
                    pf = time_prefill(m, B, T)
                    dc, measured = time_decode(m, B, T)
                    formula = formula_bytes(m.config, B, T)
                    row = [setting, name, B, T, round(pf), round(dc),
                           round(measured / 2**20, 2), round(formula / 2**20, 2),
                           round(measured / (B * T) / 1024, 2)]
                except RuntimeError as e:          # memory khatam
                    row = [setting, name, B, T, "OOM", "OOM", "", "", ""]
                rows.append(row)
                print(f"{setting:8s} {name}  B={B:<3d} T={T:<5d} | prefill {row[4]:>9} tok/s | "
                      f"decode {row[5]:>8} tok/s | KV {row[6]} MB (formula {row[7]} MB)")
                if device == "mps":
                    torch.mps.empty_cache()


if __name__ == "__main__":
    print(f"Device: {device}\n")

    # 1. Trained models
    trained = {"MQA": load_trained("mqa"), "MHA": load_trained("mha")}
    for name, m in trained.items():
        print(f"Cache correctness {name}: max diff = {check_correctness(m):.2e}")
    print()
    bench("trained", trained, batches=[1, 8, 32], contexts=[64, 128, 256])

    # 2. Long context, random weights (sirf performance test, quality nahi)
    print()
    long_models = {"MQA": random_model(1), "MHA": random_model(8)}
    bench("random", long_models, batches=[1, 8], contexts=[512, 1024, 2048])

    os.makedirs("results", exist_ok=True)
    with open("results/benchmark.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "model", "batch", "context", "prefill_tok_s", "decode_tok_s",
                    "kv_measured_MB", "kv_formula_MB", "kv_per_token_KB"])
        w.writerows(rows)
    print("\nSaved: results/benchmark_swapped.csv")