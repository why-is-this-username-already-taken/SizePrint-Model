#!/usr/bin/env python3
"""给 cap2000 选中的 374k 行补回 user 问题，生成 问题+回答 训练数据。"""
from __future__ import annotations
import ast, glob, json, os, re, sys, time
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(HERE))
from dataset import text_from_content

def to_pylist_content(c):
    if hasattr(c, "tolist"):
        c = c.tolist()
    return text_from_content(c)

def last_user_text(conv):
    if not conv:
        return ""
    if isinstance(conv, str):
        try:
            conv = json.loads(conv)
        except Exception:
            # arena-expert-5k 的 conversation 是 numpy array 的字符串表示
            ms = re.findall(r"'role': 'user'.*?'text': (\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*')", conv, re.S)
            if not ms:
                return ""
            try:
                return str(ast.literal_eval(ms[-1]))
            except Exception:
                return ""
    if not isinstance(conv, (list, tuple)):
        return ""
    for m in reversed(conv):
        if isinstance(m, dict) and str(m.get("role", "")).lower() in ("user", "human"):
            txt = to_pylist_content(m.get("content") if m.get("content") is not None else m.get("text"))
            if txt.strip():
                return txt
    return ""

def clean_prompt(s, max_chars=180):
    s = " ".join((s or "").split())
    return s[:max_chars]

def main():
    t0 = time.time()
    sel = np.load(HERE / "cache" / "selected_rows_cap2000.npy")
    sel_set = set(int(x) for x in sel.tolist())
    # 1) 读取选中行的 key
    main_pf = pq.ParquetFile(HERE / "cache" / "train_pairs.parquet")
    keys = []
    base = 0
    for b in main_pf.iter_batches(batch_size=20000, columns=["dataset", "raw_id"]):
        d = b.column("dataset").to_pylist(); r = b.column("raw_id").to_pylist()
        for i in range(len(d)):
            if base + i in sel_set:
                keys.append((str(d[i]), str(r[i])))
        base += len(d)
    print("selected", len(keys), flush=True)
    wanted = {f"{ds}\t{rid}" for ds, rid in keys}
    prompts = {}
    def put(ds, rid, p):
        k = f"{ds}\t{rid}"
        if k in wanted and k not in prompts:
            prompts[k] = clean_prompt(p)

    # 2) 140k / 100k / lmsys / expert / alignment / agent10k
    extra = PROJ / "extra_datasets"
    for ds, pat, idcol, convcol in [
        ("arena-human-preference-140k", "arena-human-preference-140k/data/*.parquet", "id", "conversation_a"),
        ("arena-human-preference-100k", "arena-human-preference-100k/data/*.parquet", "question_id", "conversation_a"),
        ("lmsys-chatbot-arena-conversations", "lmsys-chatbot_arena_conversations/data/*.parquet", "question_id", "conversation_a"),
    ]:
        for f in sorted(glob.glob(str(extra / pat))):
            for b in pq.ParquetFile(f).iter_batches(batch_size=1024, columns=[idcol, convcol]):
                d = b.column(idcol).to_pylist(); c = b.column(convcol).to_pylist()
                for rid, conv in zip(d, c):
                    put(ds, str(rid), last_user_text(conv))
        print("done", ds, len(prompts), round(time.time()-t0,1), flush=True)
    # expert 5k
    ds = "arena-expert-5k"
    f = str(extra / ds / "data" / "train-00000-of-00001.parquet")
    pf = pq.ParquetFile(f)
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["id", "conversation_a"]).to_pylist()
        for row in t:
            put(ds, str(row["id"]), last_user_text(row["conversation_a"]))
    print("done", ds, len(prompts), round(time.time()-t0,1), flush=True)
    # 55k prompt csv
    ds = "arena-human-preference-55k"
    for chunk in pd.read_csv(extra / ds / "train.csv", usecols=["id", "prompt"], chunksize=4000):
        for rid, raw in zip(chunk["id"], chunk["prompt"]):
            try:
                arr = json.loads(raw) if isinstance(raw, str) else raw
                if isinstance(arr, list):
                    p = next((x for x in reversed(arr) if isinstance(x, str) and x.strip()), "")
                else:
                    p = str(arr or "")
            except Exception:
                p = str(raw or "")
            put(ds, str(rid), p)
    print("done", ds, len(prompts), round(time.time()-t0,1), flush=True)
    # arena-hard-auto
    ds = "arena-hard-auto"
    for f in sorted(glob.glob(str(extra / ds / "data" / "*" / "model_answer" / "*.jsonl"))):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip(): continue
                try: j = json.loads(line)
                except Exception: continue
                put(ds, str(j.get("uid", "")), last_user_text(j.get("messages") or []))
    print("done", ds, len(prompts), round(time.time()-t0,1), flush=True)
    # agent-arena-alignment / 10k
    for ds, base_dir in [("agent-arena-alignment", PROJ/"extra_datasets"/"agent-arena-alignment"/"data"/"sessions"),
                         ("agent-arena-10k", PROJ/"agent-arena-10k"/"data"/"sessions")]:
        for f in sorted(glob.glob(str(base_dir / "*.parquet"))):
            for b in pq.ParquetFile(f).iter_batches(batch_size=64, columns=["session_id", "messages"]):
                d = b.column("session_id").to_pylist(); c = b.column("messages").to_pylist()
                for rid, msgs in zip(d, c): put(ds, str(rid), last_user_text(msgs))
        print("done", ds, len(prompts), round(time.time()-t0,1), flush=True)
    print("prompt coverage", len(prompts), "/", len(keys), flush=True)
    Path(HERE/"cache"/"prompt_lookup_cap2000.json").write_text(json.dumps(prompts, ensure_ascii=False))

    # 3) 流式生成带问题的 pairs parquet
    out = HERE / "cache" / "train_pairs_prompt.parquet"
    cols = ["dataset","dataset_id","raw_id","model","text","params_b","target_log10","target_log10_clipped","confidence","weight","sigma","bin_index","soft_bins","u_low","u_high"]
    writer = None; n = 0; n_missing = 0; base = 0
    for b in main_pf.iter_batches(batch_size=10000, columns=cols):
        d = b.to_pydict(); keep_idx = [i for i in range(len(d["dataset"])) if base + i in sel_set]
        if not keep_idx:
            base += len(d["dataset"]); continue
        sub = {k: [v[i] for i in keep_idx] for k, v in d.items()}
        new_texts = []
        for ds, rid, ans in zip(sub["dataset"], sub["raw_id"], sub["text"]):
            q = prompts.get(f"{str(ds)}\t{str(rid)}", "")
            if not q: n_missing += 1
            new_texts.append((f"问题：{q}\n回答：{ans}" if q else f"回答：{ans}"))
        sub["text"] = new_texts
        table = pa.Table.from_pydict(sub)
        if writer is None:
            writer = pq.ParquetWriter(out, table.schema, compression="zstd")
        writer.write_table(table); n += len(keep_idx); base += len(d["dataset"])
        if n % 50000 < 10000: print("wrote", n, round(time.time()-t0,1), flush=True)
    if writer: writer.close()
    print("saved", out, "rows", n, "no_prompt", n_missing, round(time.time()-t0,1), flush=True)

if __name__ == "__main__":
    main()
