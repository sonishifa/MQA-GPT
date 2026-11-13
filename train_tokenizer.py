"""
train_tokenizer.py - Train a 16k byte-level BPE tokenizer and convert the text to token ids.

    data/tokenizer.json            the tokenizer
    data/train.bin, data/val.bin   token ids as uint16 (16k vocabulary fits in 16 bits)
"""
import numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

VOCAB_SIZE = 16000
TRAIN_SUBSET_CHARS = 100_000_000   # train the tokenizer on the first ~100 MB of text (keeps tokenizer training memory low)


# ---------- 1. Train the tokenizer ----------
def text_iterator(path, max_chars):
    total = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield line
            total += len(line)
            if total >= max_chars:
                break


tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()

trainer = trainers.BpeTrainer(
    vocab_size=VOCAB_SIZE,
    special_tokens=["<|endoftext|>"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    min_frequency=2,
)
tok.train_from_iterator(text_iterator("data/train.txt", TRAIN_SUBSET_CHARS), trainer)
tok.save("data/tokenizer.json")
print("Tokenizer saved. Vocab size:", tok.get_vocab_size())


# ---------- 2. Convert text to token ids ----------
def encode_file(inp, out, batch_size=10000):
    chunks, batch = [], []

    def flush():
        encodings = tok.encode_batch(batch)
        ids = [i for e in encodings for i in e.ids]
        chunks.append(np.array(ids, dtype=np.uint16))
        batch.clear()

    with open(inp, encoding="utf-8") as f:
        for line in f:
            batch.append(line)
            if len(batch) == batch_size:
                flush()
    if batch:
        flush()
    arr = np.concatenate(chunks)
    arr.tofile(out)
    print(f"{out}: {len(arr)/1e6:.1f}M tokens")


encode_file("data/train.txt", "data/train.bin")
encode_file("data/val.txt", "data/val.bin")

# ---------- 3. Quick check ----------
sample = "The quick brown fox jumps over the lazy dog."
ids = tok.encode(sample).ids
print("Sample ids:", ids)
print("Decoded back:", tok.decode(ids))
