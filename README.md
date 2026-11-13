# MQA-GPT: Multi-Query vs Multi-Head Attention in a Small GPT

A small GPT-style language model trained **from scratch on a laptop (Apple M4, 16 GB)** to study **Multi-Query Attention (MQA)** in depth, by comparing it with standard **Multi-Head Attention (MHA)** in quality, KV-cache memory and generation speed.

**Research question:** Can MQA reduce KV-cache memory and speed up autoregressive generation compared with MHA, while keeping similar language-model quality?

**Short answer:** Yes for memory, partly for speed, at a small but consistent quality cost.

---

## Key Results

| | MHA | MQA |
|---|---|---|
| Validation loss (mean ± std, 3 seeds) | **4.437 ± 0.008** | 4.494 ± 0.003 |
| Perplexity | 84.5 | 89.5 (~6% higher) |
| KV cache per token (fp32) | 12,288 bytes | **1,536 bytes (8× smaller)** |
| Largest batch at context 2048 (6 GB limit) | 168 | **1,344 (8×)** |
| Decode speed-up, batch 32, context 2048 (Apple GPU) | 1× | **2.38×** |
| Decode speed-up, batch 1, context ≤ 512 (Apple GPU) | 1× | ~1.0× |

- **Quality:** MQA's validation loss is 0.05–0.06 higher than MHA's in every seed (mean 0.057). The training loss shows the same gap, so this is lost capacity, not overfitting.
- **Parameters:** Adding the removed parameters back in the feed-forward layer recovers at most about a fifth of the gap, and that recovery is within seed noise. We only tested one way of spending the parameters (FFN width).
- **Memory:** The KV cache is 8× smaller, so 8× more sequences fit in the same memory.
- **Speed:** MQA decodes faster only when the KV cache is large (long context and large batch). For small caches, per-step overhead dominates and both models run at the same speed.
- **Heads:** MQA's query heads attend more alike than MHA's on average, but they are still far from identical.

---

## What MQA Is

During generation, a Transformer stores the **keys (K)** and **values (V)** of all previous tokens in a **KV cache**, so it does not recompute them for every new token. Each new token must read the whole cache.

- **MHA:** each of the 8 attention heads has its own Q, K and V. The cache stores 8 K/V heads per token.
- **MQA** (Shazeer, 2019): each head keeps its own Q, but **all 8 heads share one K and one V**. The cache stores 1 K/V head per token, 8× less.

In this project only the K/V projection changes. MHA projects 256 → 512 (8 K + 8 V heads of size 32), MQA projects 256 → 64 (1 K + 1 V head). That is 131,584 vs 16,448 parameters per layer. Everything else is identical.

---

## Setup

| Item | Details |
|---|---|
| Base code | Adapted from Andrej Karpathy's [build-nanogpt](https://github.com/karpathy/build-nanogpt) (GPT-2 architecture) |
| Dataset | [WikiText-103 raw](https://huggingface.co/datasets/Salesforce/wikitext) (`wikitext-103-raw-v1`), cleaned (`@-@` artifacts fixed, empty lines removed, `<|endoftext|>` between articles) |
| Tokenizer | Own byte-level BPE, 16k vocabulary |
| Tokens | 123.7M train, 0.26M validation |
| Hardware | Apple M4 MacBook, 16 GB unified memory, PyTorch `mps` backend, fp32 |

### Model (same for all runs)

| Parameter | Value |
|---|---|
| Architecture | GPT-2 style decoder-only Transformer |
| Layers | 6 |
| d_model | 256 |
| Query heads | 8 (head dim 32) |
| K/V heads | 8 (MHA) / 1 (MQA) |
| Context length | 256 |
| Feed-forward size | 1024 (1248 for parameter-matched MQA) |
| Positions | Learned position embeddings |
| Embeddings | Input/output weight tying |
| Parameters | MHA 8.90M, MQA 8.21M, parameter-matched MQA 8.90M |

### Training (same for all runs)

| Setting | Value |
|---|---|
| Optimizer | AdamW (β1 0.9, β2 0.95, weight decay 0.1) |
| Learning rate | 1e-3 peak, 100-step warmup, cosine decay to 1e-4 |
| Batch | 65,536 tokens per step (micro-batch 16 × 256, gradient accumulation 16) |
| Steps | 1,500 (~98M tokens, ~0.8 epoch) |
| Gradient clipping | 1.0 |
| Seeds | 1337, 42, 7 |
| Data order | Identical for every run |
| Validation | Same first 20 batches (16 × 256 tokens) of the validation split at every evaluation |

Nine runs in total: MHA, MQA and parameter-matched MQA, each with three seeds.

---

## Detailed Results

### 1. Quality

Final validation loss, evaluated on the final checkpoints with `eval_ckpt.py`:

| Model | Seed 1337 | Seed 42 | Seed 7 | Mean ± std | Perplexity |
|---|---|---|---|---|---|
| MHA | 4.4368 | 4.4447 | 4.4289 | **4.437 ± 0.008** | 84.5 |
| MQA | 4.4971 | 4.4932 | 4.4908 | 4.494 ± 0.003 | 89.5 |
| MQA param-matched | 4.4864 | 4.4663 | 4.4908 | 4.481 ± 0.013 | 88.3 |

![Final validation loss](results/plots/c_final_loss.png)

Gaps within the same seed:

| Comparison | Validation-loss gap per seed | Mean | Train-loss gap (last 50 steps), mean |
|---|---|---|---|
| MQA − MHA | 0.060, 0.049, 0.063 | **0.057** | 0.053 |
| Param-matched − MHA | 0.050, 0.022, 0.063 | 0.045 | 0.044 |
| MQA − Param-matched | 0.010, 0.027, 0.000 | 0.012 | 0.009 |

- **MQA is worse in every seed.** The MQA − MHA gap is far larger than the seed spread.
- **Parameter-matched MQA** is still worse than MHA in all three seeds, but the gap varies more (0.022 to 0.063). Its improvement over plain MQA is within seed noise. Adding the removed parameters back in the feed-forward layer recovers at most about a fifth of the gap. We only tested one way of spending the parameters (FFN width).
- **Capacity, not overfitting.** The training-loss gap at the end matches the validation gap. Training covered less than one epoch, so every training batch was new data.

![Validation loss during training](results/plots/a_val_loss.png)

**When the gap appears.** MHA and MQA were almost identical for the first ~300 steps. The gap grew between steps 400 and 1000 and settled around 0.05–0.06.

![MQA minus MHA gap](results/plots/b_gap.png)

MQA also had about 30% higher gradient norms during training (mean 0.85 vs 0.64), likely because the single shared K/V projection receives gradient from all 8 heads. Training was stable for every run.

### 2. Mechanism checks (`inspect_mqa.py`)

These verify that the implementation does what MQA should do.

- K/V shapes are (B, 8, T, 32) for MHA and (B, 1, T, 32) for MQA.
- All 8 MQA query heads read K/V head 0. Their queries are 8 different tensors.
- The model's attention matches a manual attention computation (max difference ~6e-8).
- Generation with the KV cache matches a full forward pass (max logit difference ~1e-5).
- KV cache per token: 6 layers × 2 (K, V) × heads × 32 × 4 bytes = 12,288 bytes for MHA and 1,536 bytes for MQA. The measured cache tensors equal this formula in every test.

The 8× memory reduction is true by construction (8 query heads / 1 K/V head). The measurement confirms the implementation; it is not a separate finding.

### 3. Do MQA heads still attend differently?

For each layer, we compared the attention maps of every pair of heads on 2,048 validation tokens, with two measures: mean cosine similarity (1 = identical heads) and mean Jensen-Shannon divergence (0 = identical heads). All 9 checkpoints and two untrained models were measured.

| Model | Avg cosine similarity (mean ± std, 3 seeds) | Avg JS divergence |
|---|---|---|
| Random init | 0.994 | 0.002 |
| MHA | 0.591 ± 0.011 | 0.199 ± 0.010 |
| MQA | 0.656 ± 0.022 | 0.164 ± 0.014 |
| MQA param-matched | 0.662 ± 0.019 | 0.160 ± 0.011 |

![Head similarity](results/plots/g_head_similarity.png)

- **MQA heads are more alike on average.** Every MQA seed has higher similarity and lower divergence than every MHA seed, on both measures.
- **They are still far from identical.** Training makes heads diverge strongly from the random start (0.99) in both models. Each MQA head has its own query, so it can still look at different tokens.
- **Per layer, only the direction is consistent.** In layer 0, MQA heads are slightly *less* alike than MHA heads in every seed; in layers 1–5 they are more alike in every seed. How large the difference is, and which layer has the largest difference, varies a lot between seeds. We make no claim about specific layers.
- That more similar heads explain part of the quality loss is a plausible hypothesis, but we did not test it.

### 4. KV-cache memory and headroom

![KV cache size and headroom](results/plots/d_kv_cache.png)

| Setting | MHA | MQA |
|---|---|---|
| Per token | 12 KB | 1.5 KB |
| Batch 32, 256 tokens | 96 MB | 12 MB |
| Batch 8, 2048 tokens | 192 MB | 24 MB |

**Headroom test** (`benchmark.py --headroom`): PyTorch was limited to 6 GB of GPU memory (50% of the recommended 12 GB). At context 2048 we searched for the largest batch where a full cache plus one decode step fits. MHA fits **168** sequences and MQA **1,344**, exactly 8×. In both cases the cache uses 4,032 MB.

### 5. Generation speed

Generation has two phases. **Prefill** processes the prompt in one pass. **Decode** then generates one token per step and reads the whole KV cache each step. MQA is designed to speed up decode, so this section focuses on it.

**Method** (`benchmark.py`):

- Both models use the **same decode code** (grouped-query attention without copying K/V, see Implementation notes), so the comparison is fair.
- Contexts 64–256 use the trained models. Contexts 512–2048 use random-weight models with the same architecture, because the trained models only support 256 positions. Speed does not depend on the weights.
- Each setting: 3 warm-up runs, then 10 timed runs of 64 decode steps, in each of two passes with the model order reversed. We report the median ms per decode step.
- Nothing else ran on the machine. A second full run, made while a background process was active, showed the same pattern (see Limitations).

**MQA decode speed-up over MHA, Apple M4 GPU (MPS):**

![Speed-up heatmap](results/plots/f_speedup_heatmap.png)

| Context | Batch 1 | Batch 8 | Batch 32 |
|---|---|---|---|
| 64 | 1.01× | 1.09× | 0.97× |
| 128 | 1.01× | 0.98× | 1.01× |
| 256 | 1.01× | 1.02× | 1.01× |
| 512 | 1.00× | 1.03× | 1.50× |
| 1024 | 1.16× | 1.57× | 2.14× |
| 2048 | 1.12× | 1.66× | **2.38×** |

**Why the speed-up only appears for large caches.** We fitted *time per step = a + b × cache length* for each model. The intercept *a* is the fixed cost per step (launching GPU kernels, the weight matrices, the output layer). The slope *b* is the cost that grows with the cache.

![Decode time vs cache length](results/plots/e_decode_slope.png)

- The fixed cost is about **1.9–2.5 ms per step for both models**. Until the cache is large, this dominates and the two models run equally fast.
- At batch 32 the cache-dependent cost of MHA is **3.70× higher** than MQA's (second run: 3.74×).
- This ratio cannot reach 8×. Reading K/V costs 8× less in MQA, but the attention scores (one per head and cached token) cost the same in both models. Counting bytes, the ceiling is **5.7×**.
- At batch 8 the fitted ratio (7.6×) is above that ceiling. MQA's slope there is very small and the fit is poor (R² 0.86, one outlying MHA point at context 1024), so we do not use it. At batch 1 the slopes are too small to fit reliably.

**CPU comparison.** On the CPU (4 threads) the fixed cost per step is smaller, so the cache matters sooner. MQA is faster in every CPU setting, and the cache-cost ratio at batch 32 is **4.78×**, closer to the 5.7× ceiling.

| Context | CPU batch 1 | CPU batch 8 | CPU batch 32 |
|---|---|---|---|
| 256 | 1.09× | 1.32× | 1.82× |
| 1024 | 1.30× | 1.86× | 2.89× |
| 2048 | 1.32× | 2.39× | **3.55×** |

Against MHA's fastest CPU implementation (PyTorch SDPA), MQA's best is 2.80× faster at batch 32, context 2048.

### 6. Implementation notes

For small caches, PyTorch's fused attention kernel (SDPA) makes MHA faster than our custom implementation of either model; MQA's speed advantage appears only when the KV cache is large. On Apple MPS, SDPA with `enable_gqa=True` copies the shared K/V head to every query head at each decode step (seen in the profiler as `repeat_interleave` + `clone` of shape [B,1,8,T,32]), which removes MQA's benefit; our custom decode attention groups the query heads per K/V head and never copies the cache. An earlier `torch.cat`-based cache gave a misleading 1.3× speed-up because it copied the whole cache every step, which costs 8× more for MHA.

### 7. Sample generations

Generated with `--temperature 0.8 --top_k 50`. The model is small (~9M parameters), so text is grammatical and on-style but often factually wrong.

> **Prompt:** The album was released
>
> **MHA:** The album was released on April 4 , 2005 , with a four-track track in the United States on November 20 , 2012 . It was first released on December 4 , 2009 . The song was recorded in a radio and was included on the iTunes Store in the United States ...
>
> **MQA:** The album was released on April 4 , 2005 , with a four-track track listing . The album reached number 20 on February 17 , 2013 . ...

Quality differences between MHA and MQA are hard to see in individual samples; validation loss is the main quality metric.

---

## Conclusion

MQA reduces the KV cache by exactly 8× (8 query heads / 1 K/V head), so 8× more sequences fit in the same memory. Its quality cost is small but consistent: 0.05–0.06 validation loss (~6% perplexity) in every seed. Giving the removed parameters back to the feed-forward layer does not reliably close this gap. MQA heads become more similar to each other, but remain clearly different. MQA's decode speed benefit depends on the implementation and on the cache size. It only appears when the shared K/V head is read without copying, and in this small model it reaches 2.4× on the Apple GPU and 3.6× on the CPU, only at long contexts and large batches. For small caches, fixed per-step overhead dominates and MQA is no faster.

---

## Limitations

- **Small scale.** ~9M parameters, 6 layers, fp32, one laptop, less than one epoch. The size of the quality gap and the speed numbers will differ for larger models, half precision and production inference hardware.
- **Seeds change only the initialization.** There is no dropout and the data order is fixed, so the reported std is initialization variance only and underestimates the full run-to-run variance.
- **One learning rate.** All models used the same hyperparameters; MQA's higher gradient norm suggests its best learning rate might differ.
- **Validation subset.** Every evaluation uses the same first 20 batches of the validation split (81,920 of 259,063 tokens, about a third).
- **Perplexity is not comparable** to published WikiText-103 numbers, which are word-level. Ours use a 16k BPE tokenizer.
- **Speed measurements.** Long contexts (512–2048) use random-weight models. The second MPS run had a background process (sanity check 26% slower than the first run); at batch 8 and 32 its speed-ups agree with the first run within about 5% at context 2048, but they differ by up to 13% at context 1024 (batch 32: 1.86× vs 2.14×) and more at batch 1, where the speed-ups are small anyway.
- **Only MHA and MQA.** Intermediate sharing (grouped-query attention with 2 or 4 K/V heads) and converting a trained MHA model to MQA ("uptraining", Ainslie et al., 2023) were out of scope.

---

## How to Run

### 1. Install

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Prepare data and tokenizer

```bash
python prepare_data.py        # download and clean WikiText-103
python train_tokenizer.py     # train the 16k BPE tokenizer, write data/train.bin and data/val.bin
```

### 3. Train

```bash
python train.py --name mha                                   # MHA
python train.py --name mqa --n_kv_head 1                     # MQA
python train.py --name mqa_pm --n_kv_head 1 --ffn_dim 1248   # parameter-matched MQA
python train.py --name mha_s42 --seed 42                     # other seeds: _s42, _s7
```

Resume an interrupted run with `--resume`. On a Mac, prefix commands with `caffeinate -i` to stop the machine from sleeping.

### 4. Evaluate and inspect

```bash
python eval_ckpt.py           # validation loss of every checkpoint, mean ± std per model
python inspect_mqa.py         # shapes, K/V sharing, cache size, head similarity
python generate.py --temperature 0.8 --top_k 50
```

### 5. Benchmark (close other programs first, keep the laptop plugged in)

```bash
python benchmark.py --tag run1                  # Apple GPU sweep: correctness, prefill, decode, slope fit
python benchmark.py --device cpu --tag run1     # same sweep on the CPU
python benchmark.py --headroom                  # largest batch at context 2048
python benchmark.py --profile                   # operations of one decode step per implementation
```

### 6. Plots

```bash
python plots.py               # writes results/plots/*.png
```

---

## Project Structure

```
MQA-GPT/
├── prepare_data.py      # download and clean WikiText-103
├── train_tokenizer.py   # 16k BPE tokenizer, text -> token files (.bin)
├── model.py             # GPT with MHA/MQA (n_kv_head), preallocated KV cache, decode attention
├── train.py             # training loop with validation, checkpoints, CSV logs
├── eval_ckpt.py         # validation loss of saved checkpoints
├── inspect_mqa.py       # mechanism checks and head similarity
├── generate.py          # interactive generation, MHA vs MQA side by side
├── benchmark.py         # memory, prefill/decode speed, headroom, profiler
├── plots.py             # figures for this README
├── data/                # tokenizer.json (text and token files are not in the repo)
├── checkpoints/         # trained models (not in the repo)
└── results/             # training logs, benchmark CSVs, head similarity, plots/
```

---

## References

- N. Shazeer (2019). *Fast Transformer Decoding: One Write-Head is All You Need.* arXiv:1911.02150. (MQA)
- J. Ainslie et al. (2023). *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints.* EMNLP 2023. (Grouped-query attention, uptraining)
- R. Pope et al. (2022). *Efficiently Scaling Transformer Inference.* arXiv:2211.05102. (Memory bandwidth in inference)
- A. Karpathy. [build-nanogpt](https://github.com/karpathy/build-nanogpt) and the lecture "Let's reproduce GPT-2 (124M)".
- S. Merity et al. (2016). *Pointer Sentinel Mixture Models.* arXiv:1609.07843. (WikiText-103); data from [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext).
