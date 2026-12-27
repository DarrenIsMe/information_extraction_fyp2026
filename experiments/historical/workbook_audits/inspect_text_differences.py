import html
import re
import unicodedata
from difflib import SequenceMatcher

import pandas as pd


FULL = "data/raw/Training_Dataset_ver3.xlsx"
MANUAL = "data/raw/Manual_Training_Dataset.xlsx"


def canon(value):
    text = html.unescape(str(value))
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", text).strip()


def main():
    a = pd.read_excel(FULL)[["docid", "text"]]
    b = pd.read_excel(MANUAL)[["docid", "text"]]
    m = a.merge(b, on="docid", suffixes=("_full", "_manual"))
    rows = []
    for r in m.itertuples():
        x, y = canon(r.text_full), canon(r.text_manual)
        ratio = SequenceMatcher(None, x, y).ratio()
        rows.append((ratio, r.docid, len(x), len(y), x[:180], y[:180]))
    for row in sorted(rows)[:20]:
        print("ratio={:.4f} docid={} full_len={} manual_len={}\nFULL={}\nMAN={}\n".format(*row))


if __name__ == "__main__":
    main()
