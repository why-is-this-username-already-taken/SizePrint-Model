#!/usr/bin/env python3
"""同一个模型实验：共享主干 + 判卷头 + 参数量头，端到端联合训练，5 折按模型严格测试。"""
import json, re, math, time, sys
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
import torch, torch.nn as nn

t0 = time.time()
root = Path('/tmp/ikp_repo/ikp-main')
summary = json.load(open(root/'data/results/evaluation_summary.json'))
configs = json.load(open(root/'configs/all_models.json'))['models']
excl = {'minimax-m1-think','hunyuan-a13b','hunyuan-a13b-think','hermes-3-405b','ling-2.6-flash','deepseek-v3.1-nex-n1','intellect-3-think','nemotron-ultra-253b'}
clean_ids = sorted(json.load(open(root/'data/probes/clean_mask.json'))['clean_ids'])
probes = {p['id']: p for p in json.load(open(root/'data/probes/final_probe_set_v8.json'))}
questions = [probes[pid]['question'] for pid in clean_ids]
golds = [probes[pid]['answer'] for pid in clean_ids]

models=[]; RES=[]; OFF=[]
for m in summary:
    name=m['model']
    if name in excl: continue
    cfg=configs.get(name,{})
    pb=cfg.get('params_B') or m.get('params_B'); tp=cfg.get('type',m.get('type','unknown'))
    if tp=='open' and pb and pb>0:
        d=json.load(open(root/f'data/results/{name}.json')); rmap={r['probe_id']:r for r in d['results']}
        models.append((name,float(pb)))
        RES.append([rmap[pid].get('model_response') or '' for pid in clean_ids])
        OFF.append(np.array([1.0 if rmap[pid].get('verdict')=='CORRECT' else 0.0 for pid in clean_ids]))
Y=np.array([x[1] for x in models]); logp=np.log10(Y); OFF=np.array(OFF)
M=len(models); K=len(clean_ids)
print('models',M,'items',K,flush=True)

order=np.argsort(Y); fold_of=np.zeros(M,dtype=int)
for rank,mi in enumerate(order): fold_of[mi]=rank%5

def overlap_feats(gold, resp):
    g=[x for x in re.split(r'[;]',str(gold)) if x.strip()]
    rl=resp.lower(); best_sub=0.0; best_j=0.0
    rt=set(re.findall(r'[a-z0-9]+',rl))
    for alt in g:
        a=re.sub(r'[^\w\s]',' ',alt.lower()); at=set(a.split())
        if not at: continue
        if a.strip() and a.strip() in rl: best_sub=1.0
        best_j=max(best_j,len(at&rt)/len(at))
    r_ref=1.0 if any(x in rl for x in ["don't know","do not know","not sure","cannot determine","can't determine","unsure","unknown"]) else 0.0
    words=len(resp.split())
    return [best_sub,best_j,r_ref,min(words,100)/100.0,1.0 if re.search(r'\b(19|20)\d\d\b',resp) else 0.0]

O=np.zeros((M*K,5),dtype=np.float32)
for i in range(M):
    for j in range(K):
        O[i*K+j]=overlap_feats(golds[j], RES[i][j])
flat_resp=[RES[i][j] for i in range(M) for j in range(K)]
OFF_flat=OFF.reshape(-1).astype(np.float32)
Yitem=np.repeat(logp.astype(np.float32), K)

vec=HashingVectorizer(analyzer='char_wb', n_features=2**16, ngram_range=(3,5), alternate_sign=False, binary=True)
R=vec.transform(flat_resp)  # binary csr
print('vectorized', R.shape, 'nnz', R.nnz, 't', round(time.time()-t0,1), flush=True)

class SharedNet(nn.Module):
    def __init__(self, dim=65536, hidden=28, dense=5):
        super().__init__()
        self.emb=nn.EmbeddingBag(dim, hidden, mode='sum')
        nn.init.uniform_(self.emb.weight, -0.02, 0.02)
        self.dense=nn.Linear(dense, hidden)
        self.head_grade=nn.Linear(hidden,1)
        self.head_param=nn.Linear(hidden,1)
    def forward(self, idx, offsets, dense):
        h=torch.relu(self.emb(idx, offsets) + self.dense(dense))
        return self.head_grade(h).squeeze(1), self.head_param(h).squeeze(1)

def batches(rows, bs=4096, shuffle=True):
    if shuffle: np.random.shuffle(rows)
    for s in range(0, len(rows), bs):
        yield rows[s:s+bs]

torch.manual_seed(42); np.random.seed(42)
pred_grade=np.zeros(M*K, dtype=np.float32)
pred_param=np.zeros(M*K, dtype=np.float32)

for f in range(5):
    tr_m = fold_of!=f; te_m = fold_of==f
    tr_rows = np.where(np.repeat(tr_m,K))[0]; te_rows = np.where(np.repeat(te_m,K))[0]
    net=SharedNet()
    opt=torch.optim.Adam(net.parameters(), lr=5e-3)
    tr_t = torch.tensor(tr_rows); te_t = torch.tensor(te_rows)
    for ep in range(12):
        net.train(); tot=0.0; nb=0
        for b in batches(tr_rows.copy()):
            b=b.astype(np.int64)
            sub=R[b]; idx=torch.from_numpy(sub.indices.astype(np.int64)); off=torch.from_numpy(sub.indptr[:-1].astype(np.int64))
            dense=torch.from_numpy(O[b]); yg=torch.from_numpy(OFF_flat[b]); yp=torch.from_numpy(Yitem[b])
            # EmbeddingBag needs contiguous offsets starting 0; sub.indptr works
            lg, lp = net(idx, off, dense)
            loss=nn.functional.binary_cross_entropy_with_logits(lg, yg) + 0.3*nn.functional.huber_loss(lp, yp)
            opt.zero_grad(); loss.backward(); opt.step()
            tot+=float(loss); nb+=1
        print(f'fold{f} ep{ep} loss{tot/nb:.4f} t{time.time()-t0:.0f}s', flush=True)
    net.eval()
    with torch.no_grad():
        for b in batches(te_rows.copy(), shuffle=False):
            b=b.astype(np.int64)
            sub=R[b]; idx=torch.from_numpy(sub.indices.astype(np.int64)); off=torch.from_numpy(sub.indptr[:-1].astype(np.int64))
            dense=torch.from_numpy(O[b])
            lg, lp = net(idx, off, dense)
            pred_grade[b]=torch.sigmoid(lg).numpy(); pred_param[b]=lp.numpy()

pred_grade=pred_grade.reshape(M,K); pred_param=pred_param.reshape(M,K)

# 判卷指标
pr=pred_grade.reshape(-1)>=0.5; gt=OFF.reshape(-1).astype(bool)
tp=int((pr&gt).sum()); fp=int((pr&~gt).sum()); fn=int((~pr&gt).sum())
gm=dict(precision=round(tp/(tp+fp+1e-9),4), recall=round(tp/(tp+fn+1e-9),4), f1=round(2*tp/(2*tp+fp+fn+1e-9),4))

def calib_and_eval(score_mat, Kdraw=50, nd=200):
    rng=np.random.default_rng(42)
    cols=np.array([rng.choice(K,size=Kdraw,replace=False) for _ in range(nd)]).T
    S=np.stack([score_mat[:,cols[:,d]].mean(1) for d in range(nd)],axis=1)  # (M,nd)
    pred=np.zeros_like(S)
    for f in range(5):
        tr=(fold_of!=f); te=(fold_of==f)
        x=S[tr]; y=logp[tr]
        # per draw closed-form linear fit
        xm=x.mean(0); ym=y.mean(); a=((x-xm)*(y-ym)[:,None]).sum(0)/(((x-xm)**2).sum(0)+1e-12); b=ym-a*xm
        pred[te]=a[None,:]*S[te]+b[None,:]
    err=np.abs(pred-logp[:,None]); w2=(err<=math.log10(2)).mean(0)*100
    return dict(k=Kdraw, mean_w2=round(float(w2.mean()),2), p10=round(float(np.percentile(w2,10)),2), p90=round(float(np.percentile(w2,90)),2), median_factor=round(float(np.median(10**err)),3))

out=dict(grader_metrics=gm)
out['joint_grade_then_calib_k50']=calib_and_eval(pred_grade,50)
out['joint_grade_then_calib_k20']=calib_and_eval(pred_grade,20)
out['joint_param_head_direct_k50']=None
# 直接参数头：每模型抽50题取预测均值
rng=np.random.default_rng(42)
vals=[]
for d in range(100):
    c=np.array([rng.choice(K,size=50,replace=False) for _ in range(M)])
    est=np.take_along_axis(pred_param,c,axis=1).mean(1)
    vals.append(float((np.abs(est-logp)<=math.log10(2)).mean()*100))
out['joint_param_head_direct_k50']=dict(mean_w2=round(float(np.mean(vals)),2), p10=round(float(np.percentile(vals,10)),2), p90=round(float(np.percentile(vals,90)),2))
nparam=sum(p.numel() for p in net.parameters()); out['model_params']=nparam; print('params',nparam); print(json.dumps(out,ensure_ascii=False), flush=True)
Path('/tmp/one_model_results_2m.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
