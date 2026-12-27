#!/usr/bin/env python3
"""导出 V15 精准模式判卷头（历史网页内嵌脚本，输出 base64；当前未编码标准见 export_grader_v17.py）。"""
import base64
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "cache" / "ikp_grader_v15"
OUT = HERE / "_runs" / "v15_web_bundle"
IKP_NEED = Path("/tmp/ikp_need")


def main():
    z = np.load(HERE / "_runs" / "v15_c_grader_final" / "grader_head.npz")
    coef = z["coef"].astype(np.float32)
    intercept = float(z["intercept"].ravel()[0])
    mu = z["trunk_mu"].astype(np.float32)
    sd = z["trunk_sd"].astype(np.float32)
    assert coef.shape[0] == 65536 + 5 + 160

    questions = json.loads((DATA / "questions.json").read_text())
    models = json.loads((DATA / "models.json").read_text())
    probes = {p["id"]: p for p in json.loads((IKP_NEED / "final_probe_set_v8.json").read_text())}
    clean_ids = json.loads((IKP_NEED / "clean_mask.json").read_text())["clean_ids"]

    # 固定 50 题：从 1,311 道 clean 题里等距抽 50 道（确定性，覆盖全部难度档）
    K = len(questions)
    sel = [int((i + 0.5) * K / 50) for i in range(50)]
    assert len(set(sel)) == 50

    # 交叉验证口径的校准与指标（OOF 概率，按模型留一）
    prob = np.load(HERE / "_runs" / "grader_v15_c_head_fast" / "grader_prob_allfeats.npy")
    mi = np.load(DATA / "model_index.npy")
    qi = np.load(DATA / "question_index.npy")
    pg = np.zeros((len(models), len(questions)), dtype=np.float64)
    pg[mi, qi] = prob
    logp = np.log10([m["params_B"] for m in models])
    score50 = pg[:, sel].mean(1)

    errs = []
    for i in range(len(models)):
        tr = np.arange(len(models)) != i
        a, b = np.polyfit(score50[tr], logp[tr], 1)
        errs.append(abs(a * score50[i] + b - logp[i]))
    errs = np.array(errs)
    loo_w2 = float((errs <= np.log10(2)).mean())
    loo_med = float(np.median(10 ** errs))

    a, b = np.polyfit(score50, logp, 1)
    a, b = float(a), float(b)

    qs = []
    for idx in sel:
        p = probes[questions[idx]]
        full_q = str(p.get("question", "")).strip()
        full_a = str(p.get("answer", "")).strip()
        qs.append({
            "id": p["id"], "tier": p.get("tier", ""), "domain": p.get("domain", ""),
            "question": full_q, "qTrain": full_q[:300], "gold": full_a[:200],
        })

    w = np.concatenate([coef, np.array([intercept], dtype=np.float32), mu, sd]).astype("<f4")
    assert w.shape[0] == 65701 + 1 + 160 + 160
    (OUT / "grader_weights.b64").write_text(base64.b64encode(w.tobytes()).decode("ascii"))

    meta = {
        "nHash": 65536, "nOverlap": 5, "trunkDim": 160,
        "nCoef": 65701, "intercept": intercept,
        "calibA": a, "calibB": b,
        "calibNote": "log10(参数量B) ≈ calibA × 50题平均判对概率 + calibB（OOF 概率拟合）",
        "metrics": {
            "graderF1": 0.962, "precision": 0.9674, "recall": 0.9567,
            "k50DrawsMeanW2": 0.5731, "k50DrawsMedianFactor": 1.806,
            "fixed50LooW2": round(loo_w2, 4), "fixed50LooMedianFactor": round(loo_med, 3),
            "models": len(models), "questionsInPool": K, "fixedQuestions": 50,
        },
        "tiers": dict(Counter(q["tier"] for q in qs)),
        "questions": qs,
    }
    (OUT / "grader_meta.json").write_text(json.dumps(meta, ensure_ascii=False))
    print("fixed50", sel[:5], "...", "tiers", meta["tiers"])
    print("calib a=%.5f b=%.5f | LOOCV w2=%.3f median=%.3f" % (a, b, loo_w2, loo_med))
    print("grader_weights.b64 bytes", (OUT / "grader_weights.b64").stat().st_size)


if __name__ == "__main__":
    main()