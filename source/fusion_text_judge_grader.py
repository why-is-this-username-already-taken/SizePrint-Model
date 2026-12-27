#!/usr/bin/env python3
import json, re, math, time
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from scipy import sparse

t0=time.time()
root=Path('/tmp/ikp_dl/ikp-main')
summary=json.load(open(root/'data/results/evaluation_summary.json'))
configs=json.load(open(root/'configs/all_models.json'))['models']
excl={'minimax-m1-think','hunyuan-a13b','hunyuan-a13b-think','hermes-3-405b','ling-2.6-flash','deepseek-v3.1-nex-n1','intellect-3-think','nemotron-ultra-253b'}
clean_ids=sorted(json.load(open(root/'data/probes/clean_mask.json'))['clean_ids'])
probes={p['id']:p for p in json.load(open(root/'data/probes/final_probe_set_v8.json'))}
questions=[probes[pid]['question'] for pid in clean_ids]
golds=[probes[pid]['answer'] for pid in clean_ids]
models=[]; Y=[]; RES=[]; OFF=[]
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
order=np.argsort(Y); fold_of=np.zeros(M,dtype=int)
for rank,mi in enumerate(order): fold_of[mi]=rank%5
print('loaded',M,K,round(time.time()-t0,1),flush=True)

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
print('overlap feats',round(time.time()-t0,1),flush=True)
vec=HashingVectorizer(analyzer='char_wb',n_features=2**16,ngram_range=(3,5),alternate_sign=False,norm='l2')
R=vec.transform(flat_resp)
Xg=sparse.hstack([R,sparse.csr_matrix(O)]).tocsr()
print('vectorized',Xg.shape,round(time.time()-t0,1),flush=True)

prob=np.zeros(M*K,dtype=np.float32)
for f in range(5):
    tr_rows=np.repeat(fold_of!=f,K); te_rows=~tr_rows
    clf=SGDClassifier(loss='log_loss',alpha=2e-5,max_iter=30,tol=1e-4,random_state=42,class_weight='balanced')
    clf.fit(Xg[tr_rows],OFF_flat[tr_rows])
    prob[te_rows]=clf.predict_proba(Xg[te_rows])[:,1]
    print('fold',f,'done',round(time.time()-t0,1),flush=True)

pr=prob>=0.5; gt=OFF_flat.astype(bool)
tp=int((pr&gt).sum()); fp=int((pr&~gt).sum()); fn=int((~pr&gt).sum())
print('grader F1',round(2*tp/(2*tp+fp+fn),4),'P',round(tp/(tp+fp),4),'R',round(tp/(tp+fn),4),flush=True)

# assemble score rows just like before: sample per-draw same subset of K items for all models
S=prob.reshape(M,K)
rng=np.random.default_rng(42)
nd=200; kdraw=50
cols=np.array([rng.choice(K,size=kdraw,replace=False) for _ in range(nd)]).T  # (k,nd)
score=np.stack([S[:,cols[:,d]].mean(1) for d in range(nd)],axis=1)  # (M,nd)
pred=np.zeros_like(score)
for f in range(5):
    tr=(fold_of!=f); te=(fold_of==f)
    x=score[tr]; y=logp[tr]
    xm=x.mean(0); ym=y.mean(); a=((x-xm)*(y-ym)[:,None]).sum(0)/(((x-xm)**2).sum(0)+1e-12); b=ym-a*xm
    pred[te]=a[None,:]*score[te]+b[None,:]
div=score.std(0)<1e-9
err=np.abs(pred-logp[:,None]); w2=(err<=math.log10(2)).mean(0)*100
print('judge-only k50 mean w2 %.2f%% (p10 %.2f p90 %.2f)'%(w2.mean(),np.percentile(w2,10),np.percentile(w2,90)),flush=True)
np.save('/tmp/ikp_judge_pred.npy', {'score':score,'pred_log10':pred,'logp':logp,'models':[m[0] for m in models],'params_b':[m[1] for m in models]}, allow_pickle=True)
print('saved',round(time.time()-t0,1),flush=True)
