# generate.py
import argparse
import torch
from torch.nn import functional as F
from tokenizers import Tokenizer
from model import GPT, GPTConfig

p = argparse.ArgumentParser()
p.add_argument("--max_new_tokens", type=int, default=60)
p.add_argument("--temperature", type=float, default=0.8)   # 0 = greedy (hamesha sabse likely token)
p.add_argument("--top_k", type=int, default=50)
p.add_argument("--seed", type=int, default=42)
args = p.parse_args()

device = "mps" if torch.backends.mps.is_available() else "cpu"
tok = Tokenizer.from_file("data/tokenizer.json")
EOT = tok.token_to_id("<|endoftext|>")


def load(name):
    ckpt = torch.load(f"checkpoints/{name}.pt", map_location=device)
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


@torch.no_grad()
def generate(model, prompt):
    ids = tok.encode(prompt).ids
    x = torch.tensor([ids], dtype=torch.long, device=device)
    g = torch.Generator().manual_seed(args.seed)      # same seed = dono models ko fair chance

    for _ in range(args.max_new_tokens):
        x_cond = x[:, -model.config.block_size:]      # max 256 tokens ka context
        logits, _ = model(x_cond)
        logits = logits[:, -1, :]                     # sirf last position ka prediction

        if args.temperature == 0:
            next_id = logits.argmax(dim=-1, keepdim=True)
        else:
            logits = logits / args.temperature
            if args.top_k:
                v, _ = torch.topk(logits, args.top_k)
                logits[logits < v[:, [-1]]] = float("-inf")   # top-k ke bahar wale hatao
            probs = F.softmax(logits, dim=-1).cpu()
            next_id = torch.multinomial(probs, 1, generator=g).to(device)

        if next_id.item() == EOT:                     # article khatam
            break
        x = torch.cat([x, next_id], dim=1)

    return tok.decode(x[0, len(ids):].tolist())


models = {"MHA": load("mha"), "MQA": load("mqa")}
print(f"Loaded MHA and MQA on {device}. Type a prompt (or 'quit').\n")

while True:
    prompt = input("Prompt: ").strip()
    if prompt.lower() in ("quit", "exit", ""):
        break
    for name, model in models.items():
        out = generate(model, prompt)
        print(f"\n[{name}] {prompt}{out}")
    print("\n" + "-" * 70 + "\n")