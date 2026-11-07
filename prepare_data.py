# prepare_data.py
import re
from datasets import load_dataset

ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")

def clean(line):
    # WikiText ke artifacts theek karo: "1 @,@ 000" -> "1,000"
    line = line.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    return line.strip()

def is_article_title(line):
    # Top-level heading: " = Title = " (section headings mein "= =" hota hai)
    return re.fullmatch(r"= [^=].* =", line) is not None

def save(split, path):
    n_lines = 0
    with open(path, "w", encoding="utf-8") as f:
        first = True
        for row in ds[split]:
            line = clean(row["text"])
            if not line:
                continue                      # khaali lines hatao
            if is_article_title(line) and not first:
                f.write("<|endoftext|>\n")    # naye article se pehle separator
            f.write(line + "\n")
            first = False
            n_lines += 1
    print(f"{split}: {n_lines} lines -> {path}")

save("train", "data/train.txt")
save("validation", "data/val.txt")