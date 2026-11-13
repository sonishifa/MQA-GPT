"""
generate.py - Complete a prompt with the trained MHA and MQA models, side by side.

Uses the KV cache: the prompt is processed once (prefill), then each new token
only processes one position (decode).

    python generate.py                                   # sampling (temperature 0.8, top-k 50)
    python generate.py --temperature 0                   # greedy: always the most likely token
    python generate.py --models mha,mqa,mqa_pm           # any trained checkpoints
"""
import argparse

import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from model import GPT, GPTConfig

p = argparse.ArgumentParser()
p.add_argument("--models", default="mha,mqa")            # checkpoint names, comma separated
p.add_argument("--max_new_tokens", type=int, default=60)
p.add_argument("--temperature", type=float, default=0.8) # 0 = greedy
p.add_argument("--top_k", type=int, default=50)          # sample only from the k most likely tokens
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()

device = "mps" if torch.backends.mps.is_available() else "cpu"
tok = Tokenizer.from_file("data/tokenizer.json")
EOT = tok.token_to_id("<|endoftext|>")


def load(name):
    ckpt = torch.load(f"checkpoints/{name}.pt", map_location="cpu")
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def pick_next(logits, generator):
    """Choose the next token id from the logits of the last position."""
    if args.temperature == 0:
        return logits.argmax().item()
    logits = logits / args.temperature
    if args.top_k:
        cutoff = torch.topk(logits, args.top_k).values[-1]
        logits = logits.masked_fill(logits < cutoff, float("-inf"))
    probs = F.softmax(logits, dim=-1).cpu()
    return torch.multinomial(probs, 1, generator=generator).item()


@torch.no_grad()
def generate(model, prompt):
    limit = model.config.block_size
    max_new = min(args.max_new_tokens, limit - 1)
    ids = tok.encode(prompt).ids[-(limit - max_new):]       # prompt + new tokens must fit the context
    generator = torch.Generator().manual_seed(args.seed)    # same seed for every model = fair comparison

    caches = model.new_cache(1, len(ids) + max_new)
    logits = model.forward_cached(torch.tensor([ids], device=device), caches)   # prefill
    out = []
    for _ in range(max_new):
        next_id = pick_next(logits[0, -1], generator)
        if next_id == EOT:                                  # end of an article
            break
        out.append(next_id)
        logits = model.forward_cached(torch.tensor([[next_id]], device=device), caches)  # decode
    return tok.decode(out)


models = {name.upper(): load(name) for name in args.models.split(",")}
print(f"Loaded {', '.join(models)} on {device}. Type a prompt (empty line or 'quit' to stop).\n")

while True:
    prompt = input("Prompt: ").strip()
    if prompt.lower() in ("", "quit", "exit"):
        break
    for name, model in models.items():
        print(f"\n[{name}] {prompt}{generate(model, prompt)}")
    print("\n" + "-" * 70 + "\n")
