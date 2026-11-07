# MQA-GPT: Multi-Head vs Multi-Query Attention in a Small GPT

A small GPT-style language model trained **from scratch on a laptop (Apple M4, 8GB)** to study how **Multi-Query Attention (MQA)** compares with standard **Multi-Head Attention (MHA)** in quality, KV-cache memory and generation speed.

**Research question:** Can MQA reduce KV-cache memory and speed up text generation compared with MHA, while keeping similar language-model quality?

---

## Key Results

| | MHA | MQA |
|---|---|---|
| Validation loss (mean of 3 seeds) | **4.437 ± 0.008** | 4.494 ± 0.003 |
| Perplexity | ~84.5 | ~89.5 (~6% higher) |
| KV cache per token | 12 KB | **1.5 KB (8× smaller)** |
| Decode speed (batch 8, 2048 tokens) | 863 tok/s | **1,167 tok/s (1.35×)** |

- MQA shrinks the KV cache by exactly **8×** (8 query heads share 1 key/value head).
- MQA decodes **~25–35% faster** at larger batch sizes and longer contexts. At batch size 1 the difference is negligible.
- MQA costs **~0.058 validation loss (~6% perplexity)**, consistently across 3 seeds.
- Giving MQA its lost parameters back (parameter-matched MQA) **did not reliably close the gap**, so the quality cost comes from sharing keys and values, not from having fewer parameters.

---

## What MQA Is

During generation, a Transformer stores past **keys (K)** and **values (V)** in a **KV cache** so it doesn't recompute them for every new token.

- **MHA:** every attention head has its own Q, K and V → large KV cache.
- **MQA:** every head has its own Q, but **all heads share one K and V** → KV cache is smaller by a factor equal to the number of heads.

---

## Setup

| Item | Details |
|---|---|
| Base code | Adapted from Andrej Karpathy's [build-nanogpt](https://github.com/karpathy/build-nanogpt) |
| Dataset | [WikiText-103 (raw)](https://huggingface.co/datasets/Salesforce/wikitext), `wikitext-103-raw-v1` |
| Tokenizer | Custom byte-level BPE, 16k vocabulary, trained on the training set |
| Training tokens available | 123.7M (train), 0.3M (validation) |
| Hardware | Apple M4 Mac, 8GB, PyTorch `mps` backend, fp32 |

### Model configuration (same for all runs)

| Parameter | Value |
|---|---|
| Architecture | GPT-2 style decoder-only Transformer |
| Layers | 6 |
| Hidden size (d_model) | 256 |
| Query heads | 8 (head dim 32) |
| KV heads | 8 (MHA) / 1 (MQA) |
| Context length | 256 |
| Feed-forward size | 1024 (1248 for parameter-matched MQA) |
| Embeddings | Shared input/output (weight tying) |
| Parameters | 8.90M (MHA), 8.21M (MQA), ~8.90M (param-matched MQA) |

### Training settings (same for all runs)

| Setting | Value |
|---|---|
| Optimizer | AdamW (β1=0.9, β2=0.95, weight decay 0.1) |
| Learning rate | 1e-3 peak, 100-step warmup, cosine decay to 1e-4 |
| Batch | 65,536 tokens per step (micro-batch 16 × 256, gradient accumulation 16) |
| Steps | 1,500 (~98M tokens, ~0.8 epoch) |
| Gradient clipping | 1.0 |
| Seeds | 1337, 42, 7 |
| Data order | Identical for every run |

---

## Detailed Results

### 1. Model quality (validation loss, 3 seeds)

| Model | Seed 1337 | Seed 42 | Seed 7 | Mean ± std |
|---|---|---|---|---|
| MHA | 4.4373 | 4.4447 | 4.4284 | **4.437 ± 0.008** |
| MQA | 4.4976 | 4.4941 | 4.4912 | 4.494 ± 0.003 |
| MQA (parameter-matched) | 4.4875 | 4.4669 | 4.4914 | 4.482 ± 0.013 |

| Comparison (within each seed) | Mean gap | Std |
|---|---|---|
| MQA − MHA | +0.058 | ±0.007 |
| Param-matched MQA − MHA | +0.045 | ±0.021 |
| Param-matched MQA − MQA | −0.012 | ±0.014 (within noise) |

**Observation:** MHA and MQA were almost identical for the first ~300 steps. The gap appeared later in training and settled around 0.05–0.06.

### 2. KV-cache memory

Theoretical memory (formula) matched the measured cache tensor sizes exactly in every test.

| Setting | MHA | MQA |
|---|---|---|
| Per token | 12 KB | 1.5 KB |
| Batch 32, 256 tokens | 96 MB | 12 MB |
| Batch 8, 2048 tokens | 192 MB | 24 MB |

KV-cache correctness check: cached vs non-cached outputs differ by only ~1e-5.

### 3. Generation speed

Prefill (processing the prompt) and decode (generating one token at a time with the KV cache) were measured separately. Each result is the mean of 5 timed runs after 2 warm-up runs. The full benchmark was run twice, with the model order swapped, and both runs showed the same pattern. Contexts longer than 256 used random-weight models, since speed does not depend on trained weights.

**Decode speed-up (MQA ÷ MHA), averaged over both runs:**

| Context | Batch 1 | Batch 8 | Batch 32 |
|---|---|---|---|
| 64 | ~0.99× | ~1.01× | 1.12× |
| 128 | ~1.10× | 1.03× | 1.23× |
| 256 | 1.04× | 1.25× | **1.29×** |
| 512 | ~1.0× | 1.30× | – |
| 1024 | 1.12× | 1.29× | – |
| 2048 | 1.14× | **1.35×** | – |

- At batch size 1 and short contexts, time is dominated by overhead and reading model weights, so MQA gives little benefit.
- At larger batches and longer contexts, reading the KV cache from memory becomes the bottleneck, and MQA's smaller cache gives a **~1.3× speed-up**.
- Prefill was also **~5–15% faster** with MQA, because its key/value projection is smaller (less compute).

### 4. Sample generations

Generated with `--temperature 0.8 --top_k 50`. The model is small (~9M parameters), so text is grammatical and on-style but often factually wrong.

> **Prompt:** The album was released
>
> **MHA:** The album was released on April 4 , 2005 , with a four-track track in the United States on November 20 , 2012 . It was first released on December 4 , 2009 . The song was recorded in a radio and was included on the iTunes Store in the United States ...
>
> **MQA:** The album was released on April 4 , 2005 , with a four-track track listing . The album reached number 20 on February 17 , 2013 . ...

Quality differences between MHA and MQA are hard to see in individual samples; validation loss is the main quality metric.

---

## Project Structure

```
MQA-GPT/
├── prepare_data.py      # download & clean WikiText-103, save train/val text
├── train_tokenizer.py   # train 16k BPE tokenizer, convert text to token files (.bin)
├── model.py             # GPT model with MHA/MQA (n_kv_head) and KV cache
├── train.py             # training loop with validation, checkpoints, CSV logging
├── eval_ckpt.py         # compute validation loss from a saved checkpoint
├── generate.py          # interactive text generation (MHA vs MQA side by side)
├── benchmark.py         # KV cache check, memory and prefill/decode speed benchmark
├── data/                # tokenizer.json (+ generated .txt/.bin files, not in repo)
├── checkpoints/         # trained models (not in repo)
└── results/             # training logs and benchmark CSVs
```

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
python prepare_data.py
python train_tokenizer.py
```

### 3. Train

```bash
# MHA baseline
python train.py --name mha

# MQA
python train.py --name mqa --n_kv_head 1

# Parameter-matched MQA
python train.py --name mqa_pm --n_kv_head 1 --ffn_dim 1248

# Other seeds
python train.py --name mha_s42 --seed 42
```

Resume an interrupted run with `--resume`. On a Mac, prefix commands with `caffeinate -i` to stop the machine from sleeping.

### 4. Evaluate, generate and benchmark

```bash
python eval_ckpt.py mha
python generate.py --temperature 0.8 --top_k 50
python benchmark.py
```

---

## Notes and Limitations

- Perplexity here uses our own 16k tokenizer, so it is **not comparable** to published word-level WikiText-103 numbers. Only MHA vs MQA comparisons within this project are meaningful.
- Training time is not compared between models, because the laptop's speed varied with temperature. Speed is compared only with the dedicated benchmark.
- Results come from a small model (~9M parameters) trained for ~0.8 epoch. The size of the MQA quality gap may differ for larger models or longer training.

---

## Acknowledgements

- Andrej Karpathy, [build-nanogpt](https://github.com/karpathy/build-nanogpt) and the "Let's reproduce GPT-2 (124M)" lecture
- Salesforce, [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext)
- Shazeer (2019), *Fast Transformer Decoding: One Write-Head is All You Need* (MQA)