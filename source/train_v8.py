#!/usr/bin/env python3
"""SizePrint V8 训练入口（预分词缓存 + 修好的组合词分词 + 主力结构组合）。

每步指标写入 ckpt_dir/train_steps.jsonl，每个 epoch 的汇总写入 train_log.jsonl。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

# Python 3.11.0rc1 兼容（远程 NPU 环境）
if not hasattr(sys, "get_int_max_str_digits"):
    def _get_max_str_digits():
        return 4300
    sys.get_int_max_str_digits = _get_max_str_digits
if not hasattr(sys, "set_int_max_str_digits"):
    def _set_int_max_str_digits(maxdigits: int) -> None:
        pass
    sys.set_int_max_str_digits = _set_int_max_str_digits

import torch
import torch.nn.functional as F
from torch.utils.data import BatchSampler, DataLoader, Dataset, SequentialSampler, Subset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tokenized_v8_data import TokenizedV8Dataset, collate_tokenized_v8  # noqa: E402
from tokenizer import VocabV6Tokenizer  # noqa: E402
from train import _batch_to_device, set_seed  # noqa: E402
from model_v8 import build_model_v8_from_config, check_budget_v8  # noqa: E402
from model_v9 import build_model_v9_from_config, check_budget_v9  # noqa: E402
from model_v10 import build_model_v10_from_config, check_budget_v10  # noqa: E402
from model_v11 import build_model_v11_from_config, check_budget_v11  # noqa: E402
from model_v12 import build_model_v12_from_config, check_budget_v12  # noqa: E402
from model_v13 import build_model_v13_from_config, check_budget_v13  # noqa: E402
from model_v14 import build_model_v14_from_config, check_budget_v14  # noqa: E402
from dataset import get_bin_index  # noqa: E402


def build_configured_model(config: dict, pad_id: int):
    ver = str(config.get("version", "v8")).lower()
    if ver == "v14":
        return build_model_v14_from_config(config, pad_id=pad_id)
    if ver == "v13":
        return build_model_v13_from_config(config, pad_id=pad_id)
    if ver == "v12":
        return build_model_v12_from_config(config, pad_id=pad_id)
    if ver == "v11":
        return build_model_v11_from_config(config, pad_id=pad_id)
    if ver == "v10":
        return build_model_v10_from_config(config, pad_id=pad_id)
    if ver == "v9":
        return build_model_v9_from_config(config, pad_id=pad_id)
    return build_model_v8_from_config(config, pad_id=pad_id)


def check_configured_budget(model, max_params: int):
    if type(model).__name__ == "SizePrintV14":
        return check_budget_v14(model, max_params)
    if type(model).__name__ == "SizePrintV13":
        return check_budget_v13(model, max_params)
    if type(model).__name__ == "SizePrintV12":
        return check_budget_v12(model, max_params)
    if type(model).__name__ == "SizePrintV11":
        return check_budget_v11(model, max_params)
    if type(model).__name__ == "SizePrintV10":
        return check_budget_v10(model, max_params)
    if type(model).__name__ == "SizePrintV9":
        return check_budget_v9(model, max_params)
    return check_budget_v8(model, max_params)


def forward_model(model, batch):
    if type(model).__name__ in ("SizePrintV10", "SizePrintV11", "SizePrintV12", "SizePrintV13", "SizePrintV14"):
        return model(
            batch["head_ids"], batch["tail_ids"], batch["struct_num"],
            batch["format_ids"], batch["language_ids"], batch.get("family_ids"),
        )
    return model(
        batch["head_ids"], batch["tail_ids"], batch["struct_num"],
        batch["format_ids"], batch["language_ids"],
    )


class WeightedSubset(Dataset):
    def __init__(self, ds, indices, multipliers=None):
        self.ds = ds
        self.indices = np.asarray(indices, dtype=np.int64)
        self.multipliers = None if multipliers is None else np.asarray(multipliers, dtype=np.float32)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        s = self.ds[idx]
        if self.multipliers is not None:
            s["weights"] = s["weights"] * float(self.multipliers[i])
        return s


def _get_batch_view(dataset, positions):
    pos = np.asarray(positions, dtype=np.int64)
    if isinstance(dataset, WeightedSubset):
        actual = dataset.indices[pos]
        batch = dataset.ds.get_batch(actual)
        if dataset.multipliers is not None:
            mult = torch.from_numpy(np.array(dataset.multipliers[pos], dtype=np.float32))
            batch["weights"] = batch["weights"] * mult
        return batch
    if isinstance(dataset, Subset):
        actual = np.asarray(dataset.indices, dtype=np.int64)[pos]
        return dataset.dataset.get_batch(actual)
    return dataset.get_batch(pos)


class FastBatchLoader:
    """num_workers=0 时的轻量批量加载器：直接用 numpy 一次拼出一个 batch。"""

    def __init__(self, dataset, batch_sampler):
        self.dataset = dataset
        self.batch_sampler = batch_sampler

    def __len__(self):
        return len(self.batch_sampler)

    def __iter__(self):
        for positions in self.batch_sampler:
            yield _get_batch_view(self.dataset, positions)


class LengthBucketBatchSampler:
    """把长度相近的样本放进同一个 batch，减少 padding 浪费；每个 epoch 重新打乱。"""

    def __init__(self, lengths, batch_size, bucket_batches=20, seed=0,
                 head_lengths=None, tail_lengths=None):
        self.lengths = np.asarray(lengths, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.bucket_batches = max(1, int(bucket_batches))
        self.seed = int(seed)
        self.epoch = 0
        self.skip_batches = 0
        self.head_lengths = None if head_lengths is None else np.asarray(head_lengths, dtype=np.int64)
        self.tail_lengths = None if tail_lengths is None else np.asarray(tail_lengths, dtype=np.int64)

    def __len__(self):
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        n = len(self.lengths)
        if self.head_lengths is not None and self.tail_lengths is not None:
            # 头长按 10 token 分箱，再按尾长排序：两段 padding 都小很多。
            head_bin = self.head_lengths // 10
            key = head_bin.astype(np.int64) * 100000 + self.tail_lengths.astype(np.int64)
            order = np.argsort(key + rng.normal(0.0, 1.0, size=n), kind="stable")
        else:
            order = np.argsort(self.lengths + rng.normal(0.0, 2.0, size=n), kind="stable")
        bucket_size = self.batch_size * self.bucket_batches
        batches = []
        for start in range(0, n, bucket_size):
            bucket = order[start:start + bucket_size].copy()
            rng.shuffle(bucket)
            for j in range(0, len(bucket), self.batch_size):
                batches.append(bucket[j:j + self.batch_size].tolist())
        rng.shuffle(batches)
        skip = int(self.skip_batches)
        self.skip_batches = 0
        if skip > 0:
            batches = batches[skip:]
        return iter(batches)


def resolve_device(name: str):
    if name == "cpu":
        return torch.device("cpu")
    if name in ("auto", "npu"):
        try:
            import torch_npu  # noqa: F401
            if hasattr(torch, "npu") and torch.npu.is_available():
                return torch.device("npu")
        except Exception:
            if name == "npu":
                raise
    if name == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def compute_loss_and_metric_tensors_v8(out, batch, config):
    lc = config["loss"]
    raw_weights = batch["weights"].clamp(min=1e-6)
    weights = raw_weights
    cw_override = lc.get("confidence_weights")
    if cw_override:
        w_pub = float(cw_override.get("public", 1.0))
        w_med = float(cw_override.get("medium", 0.5))
        w_low = float(cw_override.get("low", 0.25))
        weights = torch.where(
            raw_weights >= 0.95,
            torch.full_like(raw_weights, w_pub),
            torch.where(
                raw_weights >= 0.85,
                torch.full_like(raw_weights, w_med),
                torch.full_like(raw_weights, w_low),
            ),
        ).clamp(min=1e-6)
    w_main = float(lc.get("w_main", 1.0))
    w_bin = float(lc.get("w_bin", 0.3))

    main_elem = F.smooth_l1_loss(
        out["log10_pred"], batch["target_log10"], reduction="none", beta=float(lc.get("huber_delta", 3.0))
    )
    log_probs = F.log_softmax(out["fine_logits"], dim=-1)
    fine_elem = -(batch["fine_soft_bins"] * log_probs).sum(dim=-1)

    total_elem = w_main * main_elem + w_bin * fine_elem
    w_cons = float(lc.get("w_consistency", 0.0))
    cons_elem = None
    if w_cons > 0 and "log10_reg" in out and "log10_expect" in out:
        cons_elem = F.smooth_l1_loss(
            out["log10_reg"], out["log10_expect"], reduction="none",
            beta=float(lc.get("consistency_delta", 0.5)),
        )
        total_elem = total_elem + w_cons * cons_elem
    w_thresh = float(lc.get("w_thresh", 0.0))
    thresh_elem = torch.relu(main_elem.detach() * 0.0 + (out["log10_pred"] - batch["target_log10"]).abs() - math.log10(2.0))
    if w_thresh > 0:
        total_elem = total_elem + w_thresh * thresh_elem

    aux_logits = out.get("aux_logits", {})
    aux_specs = (
        ("language", "language_ids", "w_language", 0.1),
        ("format", "format_ids", "w_format", 0.1),
        ("length", "length_ids", "w_length", 0.1),
        ("dataset", "dataset_ids", "w_dataset", 0.1),
        ("family", "family_ids", "w_family", 0.0),
    )
    aux_parts = {}
    for name, key, wkey, default_w in aux_specs:
        if name in aux_logits:
            ce = F.cross_entropy(aux_logits[name], batch[key], reduction="none")
            w_aux = float(lc.get(wkey, default_w))
            total_elem = total_elem + w_aux * ce
            aux_parts[name] = (ce, w_aux)
    if "open" in aux_logits:
        open_target = (raw_weights >= 0.95).long()
        ce = F.cross_entropy(aux_logits["open"], open_target, reduction="none")
        w_open = float(lc.get("w_open", 0.0))
        total_elem = total_elem + w_open * ce
        aux_parts["open"] = (ce, w_open)

    loss = (total_elem * weights).sum() / weights.sum()

    with torch.no_grad():
        w_sum = weights.detach().sum()
        loss_d = loss.detach()
        main_mean = (main_elem.detach() * weights).sum() / w_sum
        fine_mean = (fine_elem.detach() * weights).sum() / w_sum
        err_log10 = (out["log10_pred"].detach() - batch["target_log10"]).abs()
        pred_bin = out["bin_probs"].detach().argmax(dim=-1)
        loss_main = w_main * main_mean
        loss_bin = w_bin * fine_mean
        tensors = {
            "loss": loss_d,
            "main_huber": main_mean,
            "fine_ce": fine_mean,
            "loss_main": loss_main,
            "loss_bin": loss_bin,
            "loss_reg_share": loss_main / torch.clamp(loss_d, min=1e-12),
            "mae_log10": err_log10.mean(),
            "avg_factor_error": torch.pow(10.0, err_log10).mean(),
            "within_2x": (err_log10 <= math.log10(2.0)).float().mean(),
            "bin_acc": (pred_bin == batch["bin_index"]).float().mean(),
            "pred_std_log10": out["log10_pred"].detach().float().std(unbiased=False),
            "thresh_hinge": thresh_elem.mean(),
        }
        if cons_elem is not None:
            tensors["consistency_gap"] = cons_elem.detach().mean()
        if "log10_expect" in out:
            err_expect = (out["log10_expect"].detach() - batch["target_log10"]).abs()
            tensors["expect_mae_log10"] = err_expect.mean()
        for name, (elem, w_aux) in aux_parts.items():
            ce_mean = (elem.detach() * weights).sum() / w_sum
            tensors[f"aux_{name}_ce"] = ce_mean
            tensors[f"loss_aux_{name}"] = w_aux * ce_mean
            if name == "family":
                tensors["aux_family_acc"] = (aux_logits[name].detach().argmax(dim=-1) == batch[key]).float().mean()
            if name == "open":
                tensors["aux_open_acc"] = (aux_logits[name].detach().argmax(dim=-1) == open_target).float().mean()
    return loss, {k: v.detach() for k, v in tensors.items()}


def compute_loss_and_metrics_v8(out, batch, config):
    loss, tensors = compute_loss_and_metric_tensors_v8(out, batch, config)
    keys = list(tensors.keys())
    vals = torch.stack([tensors[k] for k in keys]).detach().cpu().tolist()
    return loss, {k: float(v) for k, v in zip(keys, vals)}


def evaluate_v8(model, loader, device, config):
    model.eval()
    sums = None
    keys = None
    n = 0
    with torch.no_grad():
        for batch in loader:
            batch = _batch_to_device(batch, device)
            out = forward_model(model, batch)
            _, m = compute_loss_and_metric_tensors_v8(out, batch, config)
            if sums is None:
                keys = list(m.keys())
                sums = {k: torch.zeros_like(m[k]) for k in keys}
            bsz = batch["head_ids"].shape[0]
            n += bsz
            for k, v in m.items():
                sums[k] = sums[k] + v * bsz
    vals = torch.stack([sums[k] / max(n, 1) for k in keys]).detach().cpu().tolist()
    return {k: float(v) for k, v in zip(keys, vals)}


_RELOAD_PY_NAMES = (
    "train_v8.py", "model_v8.py", "model_v9.py", "model_v10.py", "model_v11.py", "family_map.py",
    "tokenized_v8_data.py", "tokenizer.py", "train.py", "dataset.py", "features_v8.py",
)


def _reload_files():
    return [HERE / name for name in _RELOAD_PY_NAMES if (HERE / name).exists()]


def _code_signature(config_path):
    h = hashlib.sha256()
    for p in _reload_files():
        try:
            h.update(p.name.encode("utf-8"))
            h.update(p.read_bytes())
        except OSError:
            pass
    if config_path is not None:
        p = Path(config_path)
        try:
            h.update(b"config:")
            h.update(p.name.encode("utf-8"))
            h.update(p.read_bytes())
        except OSError:
            pass
    return h.hexdigest()


def _validate_reload(config_path):
    try:
        for p in _reload_files():
            compile(p.read_text(encoding="utf-8"), str(p), "exec")
        if config_path is not None:
            json.loads(Path(config_path).read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"
    return True, ""


def _to_cpu_state(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu_state(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_state(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_state(v) for v in obj)
    return obj


def _shutdown_loader(loader):
    if loader is None:
        return
    it = getattr(loader, "_iterator", None)
    if it is not None and hasattr(it, "_shutdown_workers"):
        try:
            it._shutdown_workers()
        except Exception:
            pass
    try:
        loader._iterator = None
    except Exception:
        pass


def _capture_rng_state(device):
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if device.type == "npu":
        try:
            state["npu"] = torch.npu.get_rng_state()
        except Exception:
            pass
    elif device.type == "cuda":
        try:
            state["cuda"] = torch.cuda.get_rng_state()
        except Exception:
            pass
    return state


def _restore_rng_state(state, device):
    try:
        if "python" in state:
            random.setstate(state["python"])
    except Exception:
        pass
    try:
        if "numpy" in state:
            np.random.set_state(state["numpy"])
    except Exception:
        pass
    try:
        if "torch" in state:
            t = state["torch"]
            if torch.is_tensor(t):
                t = t.cpu().to(torch.uint8)
            torch.set_rng_state(t)
    except Exception:
        pass
    if device.type == "npu" and "npu" in state:
        try:
            torch.npu.set_rng_state(state["npu"])
        except Exception:
            pass
    if device.type == "cuda" and "cuda" in state:
        try:
            torch.cuda.set_rng_state(state["cuda"])
        except Exception:
            pass


def _strip_resume_args(argv):
    out = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--resume":
            i += 2
            continue
        if a.startswith("--resume="):
            i += 1
            continue
        out.append(a)
        i += 1
    return out


def _set_cli_arg(argv, flag, value):
    out = []
    i = 0
    found = False
    while i < len(argv):
        a = argv[i]
        if a == flag:
            out.extend([flag, str(value)])
            i += 2
            found = True
            continue
        if a.startswith(flag + "="):
            out.append(f"{flag}={value}")
            i += 1
            found = True
            continue
        out.append(a)
        i += 1
    if not found:
        out.extend([flag, str(value)])
    return out


def _device_spec(device):
    if device.type == "cpu":
        return "cpu"
    if device.type in ("npu", "cuda"):
        idx = device.index if device.index is not None else 0
        return f"{device.type}:{int(idx)}"
    return str(device)


def _normalize_device_target(raw):
    s = raw.strip().lower().replace(" ", "")
    if not s or s.startswith("#"):
        return None
    if s == "cpu":
        return "cpu"
    if s.startswith("npu"):
        rest = s[3:].lstrip(":")
        if rest == "":
            rest = "0"
        if rest.isdigit():
            return f"npu:{int(rest)}"
    if s == "cuda":
        return "cuda:0"
    if s.startswith("cuda"):
        rest = s[4:].lstrip(":")
        if rest.isdigit():
            return f"cuda:{int(rest)}"
    return None


def _device_target_available(spec):
    if spec == "cpu":
        return True, ""
    dtype, _, idxs = spec.partition(":")
    try:
        idx = int(idxs or 0)
    except ValueError:
        return False, f"invalid device index: {spec}"
    if dtype == "npu":
        try:
            import torch_npu  # noqa: F401
            if not (hasattr(torch, "npu") and torch.npu.is_available()):
                return False, "torch.npu is not available"
            count = int(torch.npu.device_count())
            if idx < 0 or idx >= count:
                return False, f"npu:{idx} not found, available count={count}"
            return True, ""
        except Exception as e:
            return False, f"npu check failed: {type(e).__name__}: {e}"
    if dtype == "cuda":
        try:
            if not torch.cuda.is_available():
                return False, "cuda is not available"
            count = int(torch.cuda.device_count())
            if idx < 0 or idx >= count:
                return False, f"cuda:{idx} not found, available count={count}"
            return True, ""
        except Exception as e:
            return False, f"cuda check failed: {type(e).__name__}: {e}"
    return False, f"unsupported device: {spec}"


def _load_init_state_partial(model, state_dict: dict):
    """暖启动：加载同形状权重；允许 V13 把 MLP hidden 从 256 裁成更小的值。"""
    target = model.state_dict()
    loaded, skipped = 0, []
    for k, v in target.items():
        if k not in state_dict:
            skipped.append(k)
            continue
        src = state_dict[k]
        if src.shape == v.shape:
            v.copy_(src)
            loaded += 1
            continue
        if k == "token_low_rank.emb.weight" and src.ndim == 2 and src.shape[0] == v.shape[0] and src.shape[1] != v.shape[1]:
            v.zero_()
            cols = min(src.shape[1], v.shape[1])
            v[:, :cols].copy_(src[:, :cols])
            loaded += 1
            continue
        if k == "token_low_rank.proj.weight" and src.ndim == 2 and src.shape[0] == v.shape[0] and src.shape[1] != v.shape[1]:
            v.zero_()
            cols = min(src.shape[1], v.shape[1])
            v[:, :cols].copy_(src[:, :cols])
            loaded += 1
            continue
        if k in ("attn_pool.score.0.weight", "attn_pool.score.0.bias") and src.shape[1:] == v.shape[1:] and src.shape[0] <= v.shape[0]:
            v.zero_()
            v[:src.shape[0]].copy_(src)
            loaded += 1
            continue
        if k == "attn_pool.score.2.weight" and src.shape[0] <= v.shape[0] and src.shape[1] <= v.shape[1]:
            v.zero_()
            v[:src.shape[0], :src.shape[1]].copy_(src)
            loaded += 1
            continue
        if k == "attn_pool.score.2.bias" and src.shape[0] <= v.shape[0]:
            v[:src.shape[0]].copy_(src)
            loaded += 1
            continue
        if k == "mlp.1.weight" and src.ndim == 2 and src.shape[1] == v.shape[1] and v.shape[0] < src.shape[0]:
            v.copy_(src[:v.shape[0]])
            loaded += 1
            continue
        if k == "mlp.1.bias" and src.ndim == 1 and v.shape[0] < src.shape[0]:
            v.copy_(src[:v.shape[0]])
            loaded += 1
            continue
        if k == "mlp.4.weight" and src.ndim == 2 and src.shape[0] == v.shape[0] and v.shape[1] < src.shape[1]:
            v.copy_(src[:, :v.shape[1]])
            loaded += 1
            continue
        skipped.append(k)
    return loaded, skipped


def train(config: dict, data_dir: Path, ckpt_dir: Path, epochs: int, batch_size: int,
          lr: float, num_workers: int, device_name: str = "auto", threads: int = 0,
          log_every: int = 200, npu_id: int = 0, metric_flush_every: int | None = None,
          resume_path: Path | None = None, init_from: Path | None = None, hot_reload: bool = False,
          save_every: int = 0,
          reload_cmd: list[str] | None = None, config_path: Path | None = None,
          device_target_file: Path | None = None, freeze_regex: str | None = None):
    tc = config["train"]
    flush_every = max(1, int(metric_flush_every if metric_flush_every is not None
                             else tc.get("metric_flush_every", 50)))
    startup_signature = _code_signature(config_path) if hot_reload else None
    seed = int(tc["seed"])
    set_seed(seed)
    device = resolve_device(device_name)
    if device.type == "npu":
        torch.npu.set_device(int(npu_id))
        device = torch.device(f"npu:{int(npu_id)}")
    elif device.type == "cuda":
        torch.cuda.set_device(0)
    else:
        n_threads = int(threads) if threads and threads > 0 else min(2, torch.get_num_threads())
        torch.set_num_threads(max(1, n_threads))
    print("device:", device, flush=True)
    target_file = (Path(device_target_file) if device_target_file is not None
                   else ckpt_dir / "device_target")
    current_device_spec = _device_spec(device)

    tokenizer = VocabV6Tokenizer(HERE / config["vocab_file"])
    model = build_configured_model(config, pad_id=tokenizer.pad_id).to(device)
    if freeze_regex:
        pat = re.compile(freeze_regex)
        frozen_n = 0
        trainable_n = 0
        for name, param in model.named_parameters():
            if pat.search(name):
                param.requires_grad_(False)
                frozen_n += param.numel()
            else:
                trainable_n += param.numel()
        if trainable_n <= 0:
            raise ValueError(f"freeze_regex {freeze_regex!r} froze every parameter")
        print(f"freeze_regex={freeze_regex!r}: frozen={frozen_n:,} trainable={trainable_n:,}", flush=True)
    check_configured_budget(model, int(config.get("parameter_budget", 2_000_000)))
    print("parameter report:", model.parameter_report(), flush=True)

    ds = TokenizedV8Dataset(data_dir)
    train_idx = np.load(data_dir / "train_idx.npy")
    val_idx = np.load(data_dir / "val_idx.npy")
    stats = json.loads((data_dir / "stats.json").read_text(encoding="utf-8"))

    sample_cfg = config.get("sampling", {})
    model_cap = int(sample_cfg.get("model_row_cap", 0) or 0)
    bin_pow = float(sample_cfg.get("bin_balance_power", 0.0) or 0.0)
    if model_cap > 0 and bool(sample_cfg.get("subsample_model_cap", False)):
        with open(data_dir / "models.txt", encoding="utf-8") as f:
            all_models = [line.rstrip("\n") for line in f]
        tr_models_all = np.array([all_models[i] for i in train_idx.tolist()])
        rng = np.random.default_rng(seed + 977)
        keep = []
        vals, inv, cnt = np.unique(tr_models_all, return_inverse=True, return_counts=True)
        by_model = {}
        for pos, model_name in enumerate(tr_models_all.tolist()):
            by_model.setdefault(model_name, []).append(pos)
        for model_name, positions in by_model.items():
            if len(positions) > model_cap:
                chosen = rng.choice(len(positions), size=model_cap, replace=False)
                keep.extend(positions[int(c)] for c in chosen)
            else:
                keep.extend(positions)
        keep = np.asarray(sorted(keep), dtype=np.int64)
        train_idx = train_idx[keep]
        print(f"sampling subsample_model_cap={model_cap}: kept {len(train_idx)} rows from {len(by_model)} models", flush=True)
    train_mult = None
    if model_cap > 0 or bin_pow > 0:
        train_mult = np.ones(len(train_idx), dtype=np.float64)
        if model_cap > 0:
            with open(data_dir / "models.txt", encoding="utf-8") as f:
                all_models = [line.rstrip("\n") for line in f]
            tr_models = np.array([all_models[i] for i in train_idx.tolist()])
            vals, inv, cnt = np.unique(tr_models, return_inverse=True, return_counts=True)
            cap_mult = np.minimum(1.0, float(model_cap) / cnt[inv].astype(np.float64))
            train_mult *= cap_mult
            print(f"sampling model_row_cap={model_cap}: {len(cnt)} models, "
                  f"capped {int((cnt > model_cap).sum())} models", flush=True)
        if bin_pow > 0:
            tr_bins = np.array([get_bin_index(x) for x in np.clip(ds.target_log10[train_idx].astype(np.float64), 1e-9, None)])
            n_bins = int(config["bins"]["count"])
            bc = np.bincount(tr_bins, minlength=n_bins).astype(np.float64)
            ratio = (len(train_idx) / float(n_bins)) / np.maximum(bc, 1.0)
            bin_mult = np.clip(ratio ** bin_pow, 0.5, 3.0)
            train_mult *= bin_mult[tr_bins]
            print("sampling bin multipliers:", np.round(bin_mult, 3).tolist(), flush=True)
        train_set = WeightedSubset(ds, train_idx, train_mult)
    else:
        train_set = Subset(ds, train_idx.tolist())
    print(f"train rows={len(train_idx)} val rows={len(val_idx)} val_models={stats['val_models']}", flush=True)

    use_bucket = bool(tc.get("length_bucketing", True)) and batch_size > 1
    if use_bucket:
        train_positions = train_set.indices if hasattr(train_set, "indices") else np.arange(len(train_set))
        head_lens = ds.head_lengths[train_positions]
        tail_lens = ds.tail_lengths[train_positions]
        lengths = head_lens + tail_lens
        use_v2_sampler = bool(tc.get("length_sampler_v2", False))
        batch_sampler = LengthBucketBatchSampler(
            lengths, batch_size, float(tc.get("length_bucket_batches", 20)), seed=seed,
            head_lengths=head_lens if use_v2_sampler else None,
            tail_lengths=tail_lens if use_v2_sampler else None,
        )
        if num_workers == 0:
            train_loader = FastBatchLoader(train_set, batch_sampler)
        else:
            train_loader = DataLoader(
                train_set, batch_sampler=batch_sampler,
                num_workers=num_workers, collate_fn=collate_tokenized_v8,
                pin_memory=False, persistent_workers=num_workers > 0,
            )
        print(f"length bucketing: {len(batch_sampler)} batches/epoch", flush=True)
    else:
        train_loader = DataLoader(
            train_set, batch_size=batch_size, shuffle=True,
            num_workers=num_workers, collate_fn=collate_tokenized_v8,
            pin_memory=False, persistent_workers=num_workers > 0,
        )
    val_subset = Subset(ds, val_idx.tolist())
    val_batch_size = int(tc.get("val_batch_size", max(batch_size, 128)))
    if num_workers == 0:
        val_sampler = BatchSampler(SequentialSampler(val_subset), val_batch_size, drop_last=False)
        val_loader = FastBatchLoader(val_subset, val_sampler)
    else:
        val_loader = DataLoader(
            val_subset, batch_size=val_batch_size, shuffle=False,
            num_workers=num_workers, collate_fn=collate_tokenized_v8,
            pin_memory=False, persistent_workers=num_workers > 0,
        )

    try:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr, weight_decay=float(tc["weight_decay"]), fused=True
        )
    except (TypeError, RuntimeError, ValueError):
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr, weight_decay=float(tc["weight_decay"]),
        )
    total_steps = max(1, epochs * len(train_loader))
    warmup = int(tc.get("warmup_steps", 200))

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math_cos(progress))

    def math_cos(p):
        return math.cos(math.pi * min(1.0, max(0.0, p)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema_decay = float(tc.get("ema_decay", 0.0) or 0.0)
    ema_start_step = int(tc.get("ema_start_step", 0) or 0)
    ema_state = None
    rdrop_weight = float(tc.get("rdrop_weight", 0.0) or 0.0)
    resume_state = None
    if resume_path is not None and Path(resume_path).exists():
        try:
            resume_state = torch.load(Path(resume_path), map_location="cpu", weights_only=False)
        except TypeError:
            resume_state = torch.load(Path(resume_path), map_location="cpu")
    start_epoch = 1
    step = 0
    rows_total = 0
    best_mae = float("inf")
    resume_epoch_step = 0
    resume_epoch_rows = 0
    if resume_state is not None:
        model.load_state_dict(resume_state["model_state"])
        optimizer.load_state_dict(resume_state["optimizer_state"])
        for opt_state in optimizer.state.values():
            for k, v in list(opt_state.items()):
                if isinstance(v, torch.Tensor):
                    opt_state[k] = v.to(device)
        scheduler.load_state_dict(resume_state["scheduler_state"])
        step = int(resume_state.get("step", 0))
        rows_total = int(resume_state.get("rows_total", 0))
        best_mae = float(resume_state.get("best_mae", float("inf")))
        if use_bucket and "sampler_epoch" in resume_state:
            batch_sampler.epoch = int(resume_state["sampler_epoch"])
        if resume_state.get("mid_epoch"):
            start_epoch = int(resume_state.get("epoch", 1))
            resume_epoch_step = int(resume_state.get("epoch_step", 0))
            resume_epoch_rows = int(resume_state.get("epoch_rows_seen", resume_epoch_step * batch_size))
        else:
            start_epoch = int(resume_state.get("epoch", 0)) + 1
        _restore_rng_state(resume_state.get("rng", {}), device)
        print(f"resumed from epoch {start_epoch - 1 if not resume_state.get('mid_epoch') else start_epoch}, "
              f"global_step={step}, epoch_step={resume_epoch_step}, best_mae={best_mae:.4f}",
              flush=True)
    elif init_from is not None and Path(init_from).exists():
        try:
            init_state = torch.load(Path(init_from), map_location="cpu", weights_only=False)
        except TypeError:
            init_state = torch.load(Path(init_from), map_location="cpu")
        if type(model).__name__ in ("SizePrintV12", "SizePrintV13", "SizePrintV14"):
            loaded_n, skipped = _load_init_state_partial(model, init_state["model_state"])
            print(
                f"initialized weights from {init_from} (epoch {init_state.get('epoch')}), optimizer reset; "
                f"loaded_tensors={loaded_n}, new/mismatched={list(skipped)}",
                flush=True,
            )
        else:
            model.load_state_dict(init_state["model_state"])
            print(f"initialized weights from {init_from} (epoch {init_state.get('epoch')}), optimizer reset", flush=True)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = ckpt_dir / "train_log.jsonl"
    step_log_path = ckpt_dir / "train_steps.jsonl"
    meta_path = ckpt_dir / "train_meta.json"
    for p in (log_path, step_log_path):
        if p.exists() and resume_state is None:
            p.unlink()

    steps_per_epoch = len(train_loader)
    meta = {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "config": config,
        "data_dir": str(data_dir),
        "ckpt_dir": str(ckpt_dir),
        "epochs": epochs,
        "batch_size": batch_size,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "optimizer": "AdamW",
        "lr": lr,
        "num_workers": num_workers,
        "train_rows": int(len(train_idx)),
        "val_rows": int(len(val_idx)),
        "val_models": stats.get("val_models", []),
        "parameter_report": model.parameter_report(),
        "step_log": step_log_path.name,
        "epoch_log": log_path.name,
        "metric_flush_every": flush_every,
        "step_log_mode": "batched_sync",
        "hot_reload": bool(hot_reload),
        "resumed_from_epoch": int(resume_state.get("epoch", 0)) if resume_state is not None else None,
        "device_target_file": str(target_file),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"step log: {step_log_path} (every step, flushed every {flush_every} steps)", flush=True)

    step_log_f = open(step_log_path, "a" if resume_state is not None else "w", encoding="utf-8")
    pending = []
    metric_keys = None
    window_t0 = None
    last_step_rec = None
    reload_request = None
    total_t0 = time.time()

    def flush_step_logs():
        nonlocal pending, window_t0, last_step_rec
        if not pending:
            return last_step_rec
        elapsed = max(1e-9, time.time() - (window_t0 or time.time()))
        n_pending = len(pending)
        total_rows = sum(item["base"]["batch_size"] for item in pending)
        avg_step_sec = elapsed / n_pending
        avg_rows_per_sec = total_rows / elapsed
        mat = torch.stack([item["vec"] for item in pending], dim=0).detach().cpu().tolist()
        for item, row in zip(pending, mat):
            rec = dict(item["base"])
            gn_idx = item["gn_idx"]
            rec["grad_norm"] = None if gn_idx is None else float(row[gn_idx])
            rec["step_sec"] = round(avg_step_sec, 6)
            rec["rows_per_sec"] = round(avg_rows_per_sec, 1)
            for i, k in enumerate(metric_keys):
                rec[k] = float(row[i])
            step_log_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            last_step_rec = rec
        step_log_f.flush()
        pending.clear()
        window_t0 = None
        return last_step_rec

    def save_mid_epoch_resume(epoch, epoch_step, n_seen, step, rows_total, best_mae):
        state = {
            "mid_epoch": True,
            "epoch": int(epoch),
            "epoch_step": int(epoch_step),
            "epoch_rows_seen": int(n_seen),
            "step": int(step),
            "rows_total": int(rows_total),
            "best_mae": float(best_mae),
            "model_state": _to_cpu_state(model.state_dict()),
            "optimizer_state": _to_cpu_state(optimizer.state_dict()),
            "scheduler_state": _to_cpu_state(scheduler.state_dict()),
            "rng": _to_cpu_state(_capture_rng_state(device)),
            "sampler_epoch": int(batch_sampler.epoch) - 1 if use_bucket else 0,
            "config": config,
        }
        tmp_file = ckpt_dir / "resume.tmp.pt"
        torch.save(state, tmp_file)
        os.replace(tmp_file, ckpt_dir / "resume.pt")

    use_bf16 = bool(tc.get("bf16", False)) and device.type == "cpu"
    try:
        for epoch in range(start_epoch, epochs + 1):
            model.train()
            sums = {}
            n_seen = 0
            n_metric = 0
            epoch_step = 0
            if (resume_state is not None and resume_state.get("mid_epoch")
                    and epoch == start_epoch):
                epoch_step = resume_epoch_step
                n_seen = resume_epoch_rows
                if use_bucket:
                    batch_sampler.skip_batches = resume_epoch_step
            t0 = time.time()
            for batch in train_loader:
                if window_t0 is None:
                    window_t0 = time.time()
                step += 1
                epoch_step += 1
                lr_used = float(optimizer.param_groups[0]["lr"])
                batch = _batch_to_device(batch, device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    out = forward_model(model, batch)
                    if rdrop_weight > 0:
                        out2 = forward_model(model, batch)
                if rdrop_weight > 0:
                    loss, metric_tensors = compute_loss_and_metric_tensors_v8(out, batch, config)
                    loss2, metric_tensors2 = compute_loss_and_metric_tensors_v8(out2, batch, config)
                    logp1 = F.log_softmax(out["fine_logits"], dim=-1)
                    logp2 = F.log_softmax(out2["fine_logits"], dim=-1)
                    p1 = logp1.exp(); p2 = logp2.exp()
                    rdrop_kl = 0.5 * ((p1 * (logp1 - logp2)).sum(dim=-1).mean()
                                      + (p2 * (logp2 - logp1)).sum(dim=-1).mean())
                    loss = 0.5 * (loss + loss2) + rdrop_weight * rdrop_kl
                    metric_tensors = {k: 0.5 * (metric_tensors[k] + metric_tensors2[k]) for k in metric_tensors}
                    metric_tensors["rdrop_kl"] = rdrop_kl.detach()
                else:
                    loss, metric_tensors = compute_loss_and_metric_tensors_v8(out, batch, config)
                if metric_keys is None:
                    metric_keys = list(metric_tensors.keys())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                grad_norm_t = None
                if tc.get("grad_clip"):
                    grad_norm_t = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), float(tc["grad_clip"])
                    )
                optimizer.step()
                scheduler.step()
                if ema_decay > 0.0:
                    if ema_state is None and step >= ema_start_step:
                        ema_state = {k: v.detach().clone() for k, v in model.named_parameters() if v.requires_grad}
                    elif ema_state is not None:
                        with torch.no_grad():
                            for name, p in model.named_parameters():
                                if p.requires_grad:
                                    ema_state[name].mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)
                bsz = int(batch["head_ids"].shape[0])
                n_seen += bsz
                n_metric += bsz
                rows_total += bsz
                for k, v in metric_tensors.items():
                    sums[k] = sums.get(k, 0.0) + v.detach() * bsz

                vecs = [metric_tensors[k].detach() for k in metric_keys]
                gn_idx = None
                if grad_norm_t is not None:
                    gn_idx = len(vecs)
                    vecs.append(grad_norm_t.detach())
                base_rec = {
                    "type": "step",
                    "step": step,
                    "epoch": epoch,
                    "epoch_step": epoch_step,
                    "batch_size": bsz,
                    "rows_seen_epoch": n_seen,
                    "rows_seen_total": rows_total,
                    "lr": lr_used,
                    "grad_clipped": bool(tc.get("grad_clip")),
                }
                pending.append({
                    "base": base_rec,
                    "vec": torch.stack(vecs).detach(),
                    "gn_idx": gn_idx,
                })
                if len(pending) >= flush_every:
                    flush_step_logs()

                if (save_every > 0 and step % save_every == 0
                        and epoch_step < steps_per_epoch):
                    save_mid_epoch_resume(epoch, epoch_step, n_seen, step, rows_total, best_mae)

                if log_every > 0 and (step % log_every == 0 or epoch_step == steps_per_epoch):
                    flush_step_logs()
                    rec = last_step_rec
                    el = time.time() - t0
                    gn = "None" if rec["grad_norm"] is None else f"{rec['grad_norm']:.3f}"
                    print(
                        f"epoch {epoch} step {step} rows={n_seen} loss={rec['loss']:.4f} "
                        f"mae_log10={rec['mae_log10']:.4f} lr={lr_used:.2e} grad_norm={gn} "
                        f"({n_seen / max(el, 1e-6):.0f} rows/s)",
                        flush=True,
                    )
            flush_step_logs()
            if sums:
                skeys = list(sums.keys())
                svals = torch.stack([sums[k] / max(n_metric, 1) for k in skeys]).detach().cpu().tolist()
                train_metrics = {k: float(v) for k, v in zip(skeys, svals)}
            else:
                train_metrics = {}
            val_metrics = evaluate_v8(model, val_loader, device, config)
            elapsed = time.time() - t0
            rec = {
                "type": "epoch",
                "epoch": epoch,
                "global_step": step,
                "rows_seen_total": rows_total,
                "epoch_seconds": round(elapsed, 1),
                "train": train_metrics,
                "val": val_metrics,
            }
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(
                f"epoch {epoch} done in {elapsed:.1f}s train_loss={train_metrics['loss']:.4f} "
                f"train_mae={train_metrics['mae_log10']:.4f} val_loss={val_metrics['loss']:.4f} "
                f"val_mae={val_metrics['mae_log10']:.4f} val_within_2x={val_metrics['within_2x']:.3f} "
                f"val_bin_acc={val_metrics['bin_acc']:.3f}",
                flush=True,
            )
            ckpt = {
                "epoch": epoch,
                "global_step": step,
                "model_state": model.state_dict(),
                "config": config,
                "val_metrics": val_metrics,
                "val_models": stats["val_models"],
                "parameter_report": model.parameter_report(),
            }
            torch.save(ckpt, ckpt_dir / "last.pt")
            torch.save(ckpt, ckpt_dir / f"epoch_{epoch}.pt")
            if val_metrics["mae_log10"] < best_mae:
                best_mae = val_metrics["mae_log10"]
                ckpt["best_epoch"] = epoch
                torch.save(ckpt, ckpt_dir / "best.pt")
            if ema_state is not None:
                ema_full = {}
                for k, v in model.state_dict().items():
                    ema_full[k] = (ema_state[k].detach().cpu() if k in ema_state else v.detach().cpu())
                ema_ckpt = dict(ckpt)
                ema_ckpt["model_state"] = ema_full
                ema_ckpt["ema_decay"] = ema_decay
                ema_ckpt["ema_start_step"] = ema_start_step
                torch.save(ema_ckpt, ckpt_dir / "ema.pt")
                print(f"ema saved: decay={ema_decay} start_step={ema_start_step}", flush=True)

            code_changed = (hot_reload and reload_cmd is not None
                            and startup_signature is not None
                            and _code_signature(config_path) != startup_signature)
            target_change = None
            if epoch < epochs and reload_cmd is not None and target_file.exists():
                try:
                    raw_target = target_file.read_text(encoding="utf-8", errors="replace")
                except OSError as e:
                    raw_target = ""
                    print(f"device target read failed: {e}", flush=True)
                target_spec = _normalize_device_target(raw_target)
                if target_spec is None:
                    if raw_target.strip():
                        print(f"device target ignored (invalid): {raw_target.strip()!r}", flush=True)
                elif target_spec != current_device_spec:
                    ok_dev, err_dev = _device_target_available(target_spec)
                    if ok_dev:
                        target_change = target_spec
                    else:
                        print(f"device target {target_spec} unavailable: {err_dev}", flush=True)
            if epoch < epochs and reload_cmd is not None and (code_changed or target_change is not None):
                ok, err = _validate_reload(config_path)
                if not ok:
                    print(f"hot reload skipped: {err}", flush=True)
                else:
                    resume_file = ckpt_dir / "resume.pt"
                    state = {
                        "epoch": epoch,
                        "step": step,
                        "rows_total": rows_total,
                        "best_mae": best_mae,
                        "model_state": _to_cpu_state(model.state_dict()),
                        "optimizer_state": _to_cpu_state(optimizer.state_dict()),
                        "scheduler_state": _to_cpu_state(scheduler.state_dict()),
                        "rng": _to_cpu_state(_capture_rng_state(device)),
                        "sampler_epoch": int(batch_sampler.epoch) if use_bucket else 0,
                    }
                    tmp_file = ckpt_dir / "resume.tmp.pt"
                    torch.save(state, tmp_file)
                    os.replace(tmp_file, resume_file)
                    cmd = list(reload_cmd) + ["--resume", str(resume_file)]
                    reasons = []
                    if code_changed:
                        reasons.append("code/config changed")
                    if target_change is not None:
                        reasons.append(f"device {current_device_spec} -> {target_change}")
                        dev_type, _, dev_idx = target_change.partition(":")
                        cmd = _set_cli_arg(cmd, "--device", dev_type)
                        if dev_type in ("npu", "cuda"):
                            cmd = _set_cli_arg(cmd, "--npu-id", dev_idx or "0")
                    reload_request = cmd
                    print(
                        f"hot reload: {'; '.join(reasons)} at epoch {epoch}; "
                        f"restarting with resume state {resume_file}",
                        flush=True,
                    )
                    break
    finally:
        try:
            flush_step_logs()
        except Exception:
            pass
        step_log_f.close()
    if reload_request is not None:
        _shutdown_loader(val_loader)
        _shutdown_loader(train_loader)
        print("exec:", " ".join(reload_request), flush=True)
        os.execv(reload_request[0], reload_request)
    print(f"training finished in {time.time() - total_t0:.1f}s; best val mae_log10 = {best_mae:.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="SizePrint V8 预分词训练入口")
    ap.add_argument("--config", default=str(HERE / "config_v8_main.json"))
    ap.add_argument("--data-dir", default=str(HERE / "cache" / "tokenized_v8"))
    ap.add_argument("--ckpt-dir", default=str(HERE / "checkpoints_v8_main"))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "npu", "cuda"])
    ap.add_argument("--npu-id", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--metric-flush-every", type=int, default=None)
    ap.add_argument("--save-every", type=int, default=500, help="每多少步保存一次可中途恢复的 resume.pt；0 关闭")
    ap.add_argument("--resume", default=None, help="从 resume.pt 恢复训练状态")
    ap.add_argument("--init-from", default=None, help="只加载已有检查点的模型权重，重新开始训练轮次")
    ap.add_argument("--hot-reload", action="store_true",
                    help="每个 epoch 结束时检查代码/配置是否变化，变化则保存状态并 exec 新代码")
    ap.add_argument("--device-target-file", default=None,
                    help="设备切换控制文件，内容 cpu 或 npu:0/npu:1；默认 ckpt_dir/device_target")
    ap.add_argument("--freeze-regex", default=None,
                    help="参数名匹配该正则的权重冻结不训练（例如长答案轻量微调只训输出头）")
    args = ap.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    tc = config["train"]
    reload_cmd = [sys.executable, "-u", str(Path(__file__).resolve())] + _strip_resume_args(sys.argv[1:])
    train(
        config, Path(args.data_dir), Path(args.ckpt_dir),
        epochs=int(args.epochs or tc["epochs"]),
        batch_size=int(args.batch_size or tc["batch_size"]),
        lr=float(args.lr or tc["lr"]),
        num_workers=args.num_workers,
        device_name=args.device,
        threads=args.threads,
        log_every=args.log_every,
        npu_id=args.npu_id,
        metric_flush_every=args.metric_flush_every,
        save_every=args.save_every,
        resume_path=Path(args.resume) if args.resume else None,
        init_from=Path(args.init_from) if args.init_from else None,
        hot_reload=args.hot_reload,
        reload_cmd=reload_cmd,
        config_path=Path(args.config),
        device_target_file=Path(args.device_target_file) if args.device_target_file else None,
        freeze_regex=args.freeze_regex,
    )


if __name__ == "__main__":
    main()