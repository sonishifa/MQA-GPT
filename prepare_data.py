"""
prepare_data.py - Download WikiText-103 (raw) and save clean train/validation text.

    data/train.txt, data/val.txt   one line per paragraph, <|endoftext|> between articles
"""
import os
import re

from datasets import load_dataset

os.makedirs("data", exist_ok=True)
ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")


def clean(line):
    # Undo WikiText's number formatting: "1 @,@ 000" -> "1,000", "3 @.@ 5" -> "3.5"
    line = line.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    return line.strip()


def is_article_title(line):
    # Article titles look like "= Title =" (section headings use "= = ... = =")
    return re.fullmatch(r"= [^=].* =", line) is not None


def save(split, path):
    n_lines = 0
    first = True
    with open(path, "w", encoding="utf-8") as f:
        for row in ds[split]:
            line = clean(row["text"])
            if not line:
                continue                              # skip empty lines
            if is_article_title(line) and not first:
                f.write("<|endoftext|>\n")            # separator before every new article
            f.write(line + "\n")
            first = False
            n_lines += 1
    print(f"{split}: {n_lines} lines -> {path}")


save("train", "data/train.txt")
save("validation", "data/val.txt")
