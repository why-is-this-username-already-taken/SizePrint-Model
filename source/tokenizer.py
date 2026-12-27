#!/usr/bin/env python3
"""SizePrint v6 词表分词器（Python 参考实现，按原 v6 规则逐条对齐）。

- NFKC、CRLF/CR -> LF、去外层空白、去零宽字符
- 空白规则：单空格分隔；单个换行 <NL>；2+ 换行 <PARA>；
  换行后缩进 <NL_INDENT>/<PARA_INDENT>；行内 2+ 空格或 Tab -> <SEP>
- 非空白文本：2~16 字符组合片段贪心最长匹配 -> 单字符基础词表 -> UTF-8 字节兜底
- 上下文窗口：<=700 字整段；>700 字取头 500 字 + 尾 200 字
"""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple


class VocabV6Tokenizer:
    def __init__(self, vocab_path: str | Path):
        self.vocab_path = Path(vocab_path)
        with self.vocab_path.open("r", encoding="utf-8") as f:
            vocab = json.load(f)

        self.vocab = vocab
        self.tokens: List[str] = vocab["tokens"]
        self.vocab_size = int(vocab["vocab_size"])
        self.special_ids: Dict[str, int] = {k: int(v) for k, v in vocab["special_ids"].items()}
        self.byte_to_id: List[int] = [int(x) for x in vocab["byte_alphabet"]["token_by_byte"]]
        assert len(self.byte_to_id) == 256
        assert len(self.tokens) == self.vocab_size

        ranges = vocab["category_ranges"]
        base_start = int(ranges["digits"][0])
        base_end = int(ranges["base_oov_topup"][1])
        combo_start, combo_end = ranges["combination"]

        # 基础单字符词表（不含 8 个特殊词、也不含组合片段）
        self.base_to_id: Dict[str, int] = {}
        for i in range(base_start, base_end):
            tok = self.tokens[i]
            if len(tok) == 1:
                self.base_to_id[tok] = i

        # 组合片段 Trie（key=None 表示词项结束）；统一用 Unicode 码点做键，
        # 与 _encode_range 中 cps 的整数编码保持一致。
        self._trie: dict = {}
        for i in range(combo_start, combo_end):
            tok = self.tokens[i]
            node = self._trie
            for ch in tok:
                node = node.setdefault(ord(ch), {})
            node[None] = i
        self._max_piece_chars = int(vocab["tokenizer"].get("max_piece_chars", 16))

        norm = vocab["tokenizer"]
        self.head_chars, self.tail_chars = norm.get("head_tail_chars", [500, 200])
        self.max_chars = int(norm.get("max_context_chars", self.head_chars + self.tail_chars))
        self.zero_width_ranges = [tuple(x) for x in norm.get("strip_zero_width_ranges", [])]

        self.pad_id = int(self.special_ids["<PAD>"])
        self.head_id = int(self.special_ids["<HEAD>"])
        self.tail_id = int(self.special_ids["<TAIL>"])
        self.sep_id = int(self.special_ids["<SEP>"])
        self.nl_id = int(self.special_ids["<NL>"])
        self.para_id = int(self.special_ids["<PARA>"])
        self.nl_indent_id = int(self.special_ids["<NL_INDENT>"])
        self.para_indent_id = int(self.special_ids["<PARA_INDENT>"])

    def _is_zero_width(self, cp: int) -> bool:
        for lo, hi in self.zero_width_ranges:
            if lo <= cp <= hi:
                return True
        return False

    def normalize(self, text) -> str:
        if text is None:
            return ""
        if not isinstance(text, str):
            text = str(text)
        text = unicodedata.normalize("NFKC", text)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = text.strip()
        if self.zero_width_ranges:
            text = "".join(ch for ch in text if not self._is_zero_width(ord(ch)))
        return text

    def _encode_range(self, cps: List[int], left: int, right: int) -> Tuple[List[int], Dict[str, int]]:
        ids: List[int] = []
        n_base = n_combo = n_byte = n_special = 0
        line_start = True
        i = left
        trie = self._trie
        base_to_id = self.base_to_id
        byte_to_id = self.byte_to_id
        max_len = self._max_piece_chars

        while i < right:
            cp = cps[i]

            if cp == 10:  # '\n'
                j = i
                while j < right and cps[j] == 10:
                    j += 1
                nl_count = j - i
                k = j
                n_sp = n_tab = 0
                while k < right and (cps[k] == 32 or cps[k] == 9):
                    if cps[k] == 32:
                        n_sp += 1
                    else:
                        n_tab += 1
                    k += 1
                has_indent = (
                    k > j
                    and not (n_sp == 1 and n_tab == 0)
                    and k < right
                    and cps[k] != 10
                )
                if has_indent:
                    ids.append(self.para_indent_id if nl_count >= 2 else self.nl_indent_id)
                    n_special += 1
                    i = k
                else:
                    ids.append(self.para_id if nl_count >= 2 else self.nl_id)
                    n_special += 1
                    i = j
                line_start = True
                continue

            if cp == 32 or cp == 9:  # ' ' or '\t'
                j = i
                n_sp = n_tab = 0
                while j < right and (cps[j] == 32 or cps[j] == 9):
                    if cps[j] == 32:
                        n_sp += 1
                    else:
                        n_tab += 1
                    j += 1
                # 行尾空白直接丢弃
                if j >= right or cps[j] == 10:
                    i = j
                    continue
                n_ws = j - i
                if line_start:
                    # 行首单个普通空格只当分隔符；其余缩进/含 Tab 记 <SEP>
                    if not (n_ws == 1 and n_tab == 0):
                        ids.append(self.sep_id)
                        n_special += 1
                else:
                    if n_ws >= 2 or n_tab > 0:
                        ids.append(self.sep_id)
                        n_special += 1
                i = j
                continue

            # 非空白文本：组合片段贪心最长匹配（最多 16 个字符）
            node = trie
            j = i
            best_len = 0
            best_id = -1
            limit = min(right, i + max_len)
            while j < limit:
                c = cps[j]
                if c == 32 or c == 10 or c == 9:
                    break
                nxt = node.get(c)
                if nxt is None:
                    break
                node = nxt
                j += 1
                term = node.get(None)
                if term is not None:
                    best_len = j - i
                    best_id = term

            if best_len >= 2 and best_id >= 0:
                ids.append(best_id)
                n_combo += 1
                i += best_len
                line_start = False
                continue

            ch = chr(cp)
            base_id = base_to_id.get(ch)
            if base_id is not None:
                ids.append(base_id)
                n_base += 1
            else:
                # 无 OOV：每个 Unicode 码点按其 UTF-8 字节逐个走 byte token
                for b in ch.encode("utf-8"):
                    ids.append(byte_to_id[b])
                    n_byte += 1
            i += 1
            line_start = False

        return ids, {
            "tokens": len(ids),
            "base": n_base,
            "combo": n_combo,
            "byte": n_byte,
            "special": n_special,
        }

    def encode_window(self, text) -> Dict[str, object]:
        """返回头/尾两段 token id 和统计。不额外插入 <HEAD>/<TAIL> 标记。"""
        norm = self.normalize(text)
        cps = [ord(ch) for ch in norm]
        total_chars = len(cps)

        if total_chars <= self.max_chars:
            head_ids, head_stats = self._encode_range(cps, 0, total_chars)
            tail_ids: List[int] = []
            tail_stats = {"tokens": 0, "base": 0, "combo": 0, "byte": 0, "special": 0}
            window_chars = total_chars
            truncated = False
        else:
            h_end = min(self.head_chars, total_chars)
            t_start = max(0, total_chars - self.tail_chars)
            head_ids, head_stats = self._encode_range(cps, 0, h_end)
            tail_ids, tail_stats = self._encode_range(cps, t_start, total_chars)
            window_chars = (h_end - 0) + (total_chars - t_start)
            truncated = True

        stats = {
            k: head_stats[k] + tail_stats[k]
            for k in ("tokens", "base", "combo", "byte", "special")
        }
        return {
            "head_ids": head_ids,
            "tail_ids": tail_ids,
            "stats": stats,
            "total_chars": total_chars,
            "window_chars": window_chars,
            "truncated": truncated,
            "text_norm": norm,
        }

    def encode(self, text, add_markers: bool = False) -> List[int]:
        """拼成单条 id 序列；add_markers=True 时在头尾段前加 <HEAD>/<TAIL>。"""
        out = self.encode_window(text)
        ids: List[int] = []
        if add_markers:
            ids.append(self.head_id)
        ids.extend(out["head_ids"])
        if out["tail_ids"]:
            if add_markers:
                ids.append(self.tail_id)
            ids.extend(out["tail_ids"])
        return ids

    def decode(self, ids: List[int]) -> str:
        """仅用于调试（字节兜底按字节拼接后解码）。"""
        pieces: List[str] = []
        pending = bytearray()
        for idx in ids:
            tok = self.tokens[int(idx)]
            if tok.startswith("<BYTE_"):
                pending.append(int(tok[6:8], 16))
                continue
            if pending:
                pieces.append(pending.decode("utf-8", errors="replace"))
                pending.clear()
            pieces.append(tok)
        if pending:
            pieces.append(pending.decode("utf-8", errors="replace"))
        return "".join(pieces)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="测试 SizePrint v6 分词器")
    ap.add_argument("--vocab", default=str(Path(__file__).resolve().parent.parent / "token_vocab_v6.json"))
    ap.add_argument("--text", default="你好，SizePrint v7 测试：**Markdown** 与 1.24B–10T。\n\n    缩进代码")
    args = ap.parse_args()
    tok = VocabV6Tokenizer(args.vocab)
    out = tok.encode_window(args.text)
    print("vocab_size:", tok.vocab_size, "head:", len(out["head_ids"]), "tail:", len(out["tail_ids"]))
    print("stats:", out["stats"], "truncated:", out["truncated"])
    print("ids:", tok.encode(args.text)[:30])