import html
import re
import unicodedata
from difflib import SequenceMatcher

import pandas as pd


ROOT = "."


def norm(value):
    text = str(value)
    for _ in range(3):
        text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "`": "'"}))
    text = text.replace("\\'", "'").replace('\\"', '"')
    text = re.sub(r'''["']''', "'", text)
    return re.sub(r"\s+", " ", text).strip()


def main():
    new = pd.read_excel('data/raw/Training_Dataset_ver3.xlsx', dtype=str)[["docid", "text"]]
    old = pd.read_csv('data/processed/force_2025/train.csv', dtype=str, keep_default_na=False)[["docid", "text"]]
    m = new.merge(old, on="docid", suffixes=("_new", "_old"))
    rows = []
    exact_norm = 0
    for r in m.itertuples():
        a, b = norm(r.text_new), norm(r.text_old)
        exact_norm += a == b
        ratio = SequenceMatcher(None, a, b).ratio()
        rows.append((ratio, r.docid, len(a), len(b), a[:220], b[:220]))
    print(f"strong_normalized_equal={exact_norm}")
    for row in sorted(rows)[:20]:
        print("ratio={:.5f} docid={} new_len={} old_len={}\nNEW={}\nOLD={}\n".format(*row))


if __name__ == "__main__":
    main()
