"""
model.py - A small GPT that can use Multi-Head Attention (MHA) or Multi-Query Attention (MQA).

Based on Andrej Karpathy's build-nanogpt (GPT-2 architecture), with two additions:

  1. `n_kv_head` chooses the attention type
        n_kv_head = n_head (8) -> MHA: every query head has its own key/value head
        n_kv_head = 1          -> MQA: all query heads share ONE key/value head

  2. A preallocated KV cache for fast text generation

Shape names used in the comments:
  B = batch size, T = sequence length, C = n_embd (256), hd = head_dim (32)
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    block_size: int = 256     # maximum context length
    vocab_size: int = 16000   # size of our BPE tokenizer
    n_layer: int = 6
    n_head: int = 8           # number of query heads
    n_kv_head: int = 8        # number of key/value heads: 8 = MHA, 1 = MQA
    n_embd: int = 256         # model width (d_model)
    ffn_dim: int = 1024       # hidden size of the feed-forward layer


# Ways to compute attention for ONE new token (used by benchmark.py to compare them).
# Training and generate.py always use the default, "custom".
#   custom        group query heads per K/V head, no copy of the shared K/V   (default)
#   custom_contig same as custom, but makes the cached K/V contiguous first
#   sdpa          PyTorch scaled_dot_product_attention
#                 (MHA: plain; MQA: with enable_gqa=True, the "v2" benchmark path)
#   repeat_sdpa   copy the shared K/V head to every query head, then plain SDPA
DECODE_IMPLS = ("custom", "custom_contig", "sdpa", "repeat_sdpa")


def kv_cache_bytes_per_token(config, bytes_per_value=4):
    """
    Theoretical KV-cache memory for one token (fp32 = 4 bytes per value):
        layers x 2 (K and V) x n_kv_head x head_dim x bytes
        MHA: 6 x 2 x 8 x 32 x 4 = 12,288 bytes (12 KB)
        MQA: 6 x 2 x 1 x 32 x 4 =  1,536 bytes (1.5 KB)
    """
    head_dim = config.n_embd // config.n_head
    return config.n_layer * 2 * config.n_kv_head * head_dim * bytes_per_value


class KVCache:
    """
    Preallocated storage for the keys and values of ONE attention layer.

        k, v shape: (B, n_kv_head, max_len, hd)
        MHA: n_kv_head = 8 -> 8 key/value heads stored per token
        MQA: n_kv_head = 1 -> 1 key/value head stored per token (8x less memory)

    Memory is allocated once. Each new token is written into the next free slot,
    so earlier entries are never copied.
    """

    def __init__(self, batch, n_kv_head, max_len, head_dim, device, dtype=torch.float32):
        shape = (batch, n_kv_head, max_len, head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.length = 0                                   # number of filled positions

    def append(self, k, v):
        """Write the new keys/values and return everything stored so far."""
        end = self.length + k.size(2)
        assert end <= self.k.size(2), "KV cache is full"
        self.k[:, :, self.length:end] = k
        self.v[:, :, self.length:end] = v
        self.length = end
        return self.k[:, :, :end], self.v[:, :, :end]

    def nbytes(self):
        """Allocated memory of this cache (keys + values), in bytes."""
        return 2 * self.k.numel() * self.k.element_size()


class CausalSelfAttention(nn.Module):
    """
    Causal self-attention with a configurable number of key/value heads.

    Projections (C = 256, hd = 32):
        q_proj : C -> n_head * hd          MHA and MQA: 256 -> 256  (8 query heads)
        kv_proj: C -> 2 * n_kv_head * hd   MHA: 256 -> 512  (8 K heads + 8 V heads)
                                           MQA: 256 -> 64   (1 K head  + 1 V head)
        c_proj : C -> C                    output projection
    """

    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        assert config.n_head % config.n_kv_head == 0
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.head_dim = config.n_embd // config.n_head
        self.q_proj = nn.Linear(config.n_embd, self.n_head * self.head_dim)
        self.kv_proj = nn.Linear(config.n_embd, 2 * self.n_kv_head * self.head_dim)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1
        self.decode_impl = "custom"          # see DECODE_IMPLS; only used when generating

    def project_qkv(self, x):
        """Return q: (B, n_head, T, hd) and k, v: (B, n_kv_head, T, hd)."""
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k, v = self.kv_proj(x).split(self.n_kv_head * self.head_dim, dim=2)
        k = k.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)
        return q, k, v

    def forward(self, x, cache=None):
        B, T, C = x.shape
        q, k, v = self.project_qkv(x)

        if cache is not None:
            k, v = cache.append(k, v)          # keys/values of all tokens so far

        if T == 1 and cache is not None:
            y = self.decode_attention(q, k, v)       # generating one new token
        else:
            # Several tokens at once (training, or the prompt during generation)
            # need a causal mask. enable_gqa=True lets the n_kv_head key/value
            # heads be shared by all n_head query heads.
            assert k.size(2) == T, "a multi-token input must start from an empty cache"
            y = F.scaled_dot_product_attention(
                q, k, v, is_causal=True,
                enable_gqa=(self.n_kv_head != self.n_head))
        y = y.transpose(1, 2).contiguous().view(B, T, C)    # merge the heads back
        return self.c_proj(y)

    def decode_attention(self, q, k, v):
        """
        Attention for ONE new token that never copies the shared keys/values.

            q: (B, n_head, 1, hd)      k, v: (B, n_kv_head, L, hd)   L = tokens in cache

        The query heads that share a K/V head are grouped together:
            MQA: q (B, 8, 1, hd) -> (B, 1, 8, hd): all 8 queries read the single K/V head
            MHA: q (B, 8, 1, hd) -> (B, 8, 1, hd): every query reads its own K/V head
        So each K/V head is read from memory once, and MQA reads 8x less data than MHA.

        self.decode_impl selects another implementation (for benchmarking only).
        """
        B = q.size(0)
        group = self.n_head // self.n_kv_head

        if self.decode_impl == "sdpa":
            return F.scaled_dot_product_attention(q, k, v, enable_gqa=(group > 1))
        if self.decode_impl == "repeat_sdpa":
            if group > 1:                                   # makes real copies of K/V
                k = k.repeat_interleave(group, dim=1)
                v = v.repeat_interleave(group, dim=1)
            return F.scaled_dot_product_attention(q, k, v)
        if self.decode_impl == "custom_contig":
            k, v = k.contiguous(), v.contiguous()

        q = q.reshape(B, self.n_kv_head, group, self.head_dim)
        scores = (q @ k.transpose(-2, -1)) * self.head_dim ** -0.5   # (B, n_kv_head, group, L)
        y = scores.softmax(dim=-1) @ v                                # (B, n_kv_head, group, hd)
        return y.reshape(B, self.n_head, 1, self.head_dim)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, config.ffn_dim)
        self.gelu = nn.GELU(approximate="tanh")
        self.c_proj = nn.Linear(config.ffn_dim, config.n_embd)
        self.c_proj.NANOGPT_SCALE_INIT = 1

    def forward(self, x):
        return self.c_proj(self.gelu(self.c_fc(x)))


class Block(nn.Module):
    """One Transformer layer: attention and feed-forward, each with a residual connection."""

    def __init__(self, config):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x, cache=None):
        x = x + self.attn(self.ln_1(x), cache)
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),   # token embeddings
            wpe=nn.Embedding(config.block_size, config.n_embd),   # position embeddings
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            ln_f=nn.LayerNorm(config.n_embd),
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = self.lm_head.weight         # weight tying
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, "NANOGPT_SCALE_INIT"):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """Training / evaluation: process whole sequences at once (no cache)."""
        B, T = idx.shape
        assert T <= self.config.block_size
        pos = torch.arange(T, dtype=torch.long, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        for block in self.transformer.h:
            x = block(x)
        logits = self.lm_head(self.transformer.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def set_decode_impl(self, impl):
        """Choose how decode attention is computed in every layer (see DECODE_IMPLS)."""
        assert impl in DECODE_IMPLS, f"unknown decode implementation: {impl}"
        for block in self.transformer.h:
            block.attn.decode_impl = impl

    def new_cache(self, batch, max_len=None):
        """Create an empty KV cache: one KVCache per layer."""
        max_len = max_len or self.config.block_size
        head_dim = self.config.n_embd // self.config.n_head
        device = self.lm_head.weight.device
        return [KVCache(batch, self.config.n_kv_head, max_len, head_dim, device)
                for _ in range(self.config.n_layer)]

    @torch.no_grad()
    def forward_cached(self, idx, caches):
        """
        Generation with a KV cache. Returns logits for the last position only.
          First call : idx = the prompt (B, T)      -> fills the cache   (prefill)
          Next calls : idx = one new token (B, 1)   -> reads the cache   (decode)
        """
        B, T = idx.shape
        start = caches[0].length
        assert start + T <= self.config.block_size, "sequence is longer than block_size"
        pos = torch.arange(start, start + T, dtype=torch.long, device=idx.device)
        x = self.transformer.wte(idx) + self.transformer.wpe(pos)
        for block, cache in zip(self.transformer.h, caches):
            x = block(x, cache)
        return self.lm_head(self.transformer.ln_f(x[:, -1:, :]))
