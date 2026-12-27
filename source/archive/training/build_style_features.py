#!/usr/bin/env python3
"""Memory-safe full-answer stylometric features aligned to tokenized_v8_cap2000_mix rows."""
from pathlib import Path
from collections import Counter
import math
import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
PARQ = HERE / "cache" / "train_pairs.parquet"
SEL = np.load(HERE / "cache" / "selected_rows_cap2000.npy")
OUT = HERE / "cache" / "style_features_v1.npz"
assert np.all(np.diff(SEL) > 0)
N_TOTAL = 737363
N_SEL = len(SEL)
mask = np.zeros(N_TOTAL, dtype=bool)
mask[SEL] = True

EN_WORDS = ["the", "of", "and", "to", "is", "in", "that", "it", "for", "with",
            "as", "be", "this", "are", "can", "will", "not", "you", "we", "have"]
ZH_WORDS = ["的", "了", "是", "我", "你", "我们", "可以", "但是", "所以", "然后",
            "首先", "其次", "最后", "总结", "注意", "建议", "希望", "如果"]
STYLE_WORDS = ["however", "therefore", "overall", "in conclusion", "important",
               "note that", "remember", "ensure", "likely", "possibly", "cannot",
               "as an ai", "sorry", "great question", "sure", "certainly"]
ZH_STYLE = ["抱歉", "无法", "作为ai", "当然", "好的", "总结", "首先", "其次", "最后"]
STARTS = ["sure", "certainly", "of course", "i'm sorry", "i cannot", "here", "to ",
          "好的", "当然", "抱歉", "无法", "首先", "简单来说", "可以"]
PUNC_CHARS = [",", "，", ".", "。", "?", "？", "!", "！", ":", "：", ";", "；",
              "(", ")", "（", "）", '"', "“", "”", "'", "-", "—", "–", "/", "\\", "@"]


def calc_one(s: str):
    if not isinstance(s, str):
        s = ""
    n = len(s)
    nn = max(1, n)
    wc = len(s.split())
    wcc = max(1, wc)
    lines = s.split("\n")
    nl = len(lines)
    cnt = Counter(s)
    low = s.lower()
    words = low.split()
    uniq_words = len(set(words))

    sent_end = (cnt.get(".", 0) + cnt.get("!", 0) + cnt.get("?", 0)
                + cnt.get("。", 0) + cnt.get("！", 0) + cnt.get("？", 0))
    ns = sent_end + 1
    f = [float(n), float(wc), float(nl), float(ns),
         n / wcc, n / max(1, nl), wc / max(1, ns),
         math.log1p(n), math.log1p(wc), math.log1p(nl), math.log1p(ns)]
    for ch in PUNC_CHARS:
        c = cnt.get(ch, 0)
        f += [float(c), c / nn * 100.0]
    for ch, name in [("\n", "newline"), ("\t", "tab"), (" ", "space")]:
        c = cnt.get(ch, 0)
        f += [float(c), c / nn * 100.0]

    star = cnt.get("*", 0)
    backtick = cnt.get("`", 0)
    hashc = cnt.get("#", 0)
    pipe = cnt.get("|", 0)
    dollar = cnt.get("$", 0)
    under = cnt.get("_", 0)
    bold = s.count("**") // 2 if star >= 2 else 0
    codefence = s.count("```")
    link = low.count("http://") + low.count("https://")
    emptyline = s.count("\n\n")
    maxline = 0
    bullet = numlist = md_header = 0
    for ln in lines:
        ln2 = ln.strip()
        if len(ln) > maxline:
            maxline = len(ln)
        if ln2.startswith("- ") or ln2.startswith("* ") or ln2.startswith("+ "):
            bullet += 1
        if ln2.startswith("#"):
            md_header += 1
        if len(ln2) > 2 and ln2[0].isdigit():
            j = 0
            while j < len(ln2) and ln2[j].isdigit():
                j += 1
            if j < len(ln2) and ln2[j] in ".)":
                numlist += 1
    fmt_vals = {"star": star, "backtick": backtick, "hash": hashc, "bullet": bullet,
                "numlist": numlist, "table": pipe, "link": link, "codefence": codefence,
                "dollar": dollar, "underscore": under, "md_header": md_header,
                "bold": bold, "emptyline": emptyline}
    for k in ["star", "backtick", "hash", "bullet", "numlist", "table", "link",
              "codefence", "dollar", "underscore", "md_header", "bold", "emptyline"]:
        c = fmt_vals[k]
        f += [float(c), c / nn * 100.0]

    zh = digits = upper = alpha = nonascii = emoji = 0
    for ch, c in cnt.items():
        o = ord(ch)
        if 0x4E00 <= o <= 0x9FFF:
            zh += c
        if ch.isdigit():
            digits += c
        if "A" <= ch <= "Z":
            upper += c
        if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            alpha += c
        if o > 127:
            nonascii += c
        if 0x1F300 <= o <= 0x1FAFF:
            emoji += c
    f += [zh / nn, digits / nn, upper / max(1, alpha), nonascii / nn,
          cnt.get(" ", 0) / nn, emoji / nn * 1000.0]

    c_en = Counter(words)
    for k in EN_WORDS:
        f.append(c_en.get(k, 0) / wcc * 100.0)
    for k in ZH_WORDS:
        f.append(cnt.get(k, 0) / wcc * 100.0)
    for k in STYLE_WORDS:
        f.append(low.count(k) / wcc * 100.0)
    for k in ZH_STYLE:
        f.append(low.count(k) / wcc * 100.0)
    for k in STARTS:
        f.append(1.0 if low.startswith(k) else 0.0)
    lstripped = s.lstrip()
    for k in ["```", "- ", "1. ", "## ", "|"]:
        f.append(1.0 if lstripped.startswith(k) else 0.0)
    f += [len(cnt) / nn, uniq_words / wcc, float(maxline), maxline / nn,
          1.0 if s.endswith("\n") else 0.0]
    return f


def feature_names():
    names = ["n_chars", "n_words", "n_lines", "n_sentences", "avg_word_len",
             "avg_line_len", "avg_sent_words", "log_chars", "log_words",
             "log_lines", "log_sents"]
    for ch in PUNC_CHARS:
        names += [f"cnt_{ord(ch)}", f"rate_{ord(ch)}"]
    for name in ["newline", "tab", "space"]:
        names += [f"cnt_{name}", f"rate_{name}"]
    for k in ["star", "backtick", "hash", "bullet", "numlist", "table", "link",
              "codefence", "dollar", "underscore", "md_header", "bold", "emptyline"]:
        names += [f"fmt_{k}", f"fmt_rate_{k}"]
    names += ["ratio_zh", "ratio_digit", "ratio_upper", "ratio_nonascii", "ratio_space", "ratio_emoji"]
    names += [f"en_{k}" for k in EN_WORDS]
    names += [f"zh_{k}" for k in ZH_WORDS]
    names += [f"style_{k.replace(' ', '_')}" for k in STYLE_WORDS]
    names += [f"zhstyle_{k}" for k in ZH_STYLE]
    names += [f"start_{i}" for i in range(len(STARTS))]
    names += [f"flag_{i}" for i in range(5)]
    names += ["uniq_char_ratio", "uniq_word_ratio", "max_line_len", "max_line_share", "trailing_nl"]
    return names


def main():
    names = feature_names()
    X = np.empty((N_SEL, len(names)), dtype=np.float32)
    pf = pq.ParquetFile(PARQ)
    seen = 0
    pos = 0
    for batch in pf.iter_batches(batch_size=4096, columns=["text"]):
        start = seen
        seen += batch.num_rows
        m = mask[start:seen]
        if not m.any():
            continue
        texts = batch.column(0).to_pylist()
        inds = np.nonzero(m)[0]
        for local_i in inds:
            row = calc_one(texts[local_i])
            if len(row) != len(names):
                raise RuntimeError((len(row), len(names)))
            X[pos] = row
            pos += 1
        old_bucket = (pos - len(inds)) // 50000
        if pos // 50000 != old_bucket:
            print("done", pos, "/", N_SEL, flush=True)
    assert pos == N_SEL, (pos, N_SEL)
    np.savez_compressed(OUT, X=X, names=np.array(names), selected=SEL)
    print("saved", OUT, X.shape, flush=True)


if __name__ == "__main__":
    main()