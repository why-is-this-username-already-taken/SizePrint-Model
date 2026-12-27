#!/usr/bin/env python3
import os, sys, json, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(os.environ.get('SIZEPRINT_ROOT', Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
from tokenizer import VocabV6Tokenizer
from features_v8 import build_numeric_struct_v8
from dataset import detect_format_class, detect_language_class
from model_v10 import build_model_v10_from_config

t0=time.time()
ikp=Path(os.environ.get('IKP_ROOT', '/path/to/ikp-main'))
summary=json.load(open(ikp/'data/results/evaluation_summary.json'))
configs=json.load(open(ikp/'configs/all_models.json'))['models']
excl={'minimax-m1-think','hunyuan-a13b','hunyuan-a13b-think','hermes-3-405b','ling-2.6-flash','deepseek-v3.1-nex-n1','intellect-3-think','nemotron-ultra-253b'}
clean_ids=sorted(json.load(open(ikp/'data/probes/clean_mask.json'))['clean_ids'])
probes={p['id']:p for p in json.load(open(ikp/'data/probes/final_probe_set_v8.json'))}

models=[]; RESP=[]
for m in summary:
    n=m['model']
    if n in excl: continue
    c=configs.get(n,{}); pb=c.get('params_B') or m.get('params_B'); tp=c.get('type',m.get('type','unknown'))
    if tp=='open' and pb and float(pb)>0:
        d=json.load(open(ikp/f'data/results/{n}.json')); rmap={r['probe_id']:r for r in d['results']}
        models.append((n,float(pb)))
        RESP.append([rmap[pid].get('model_response') or '' for pid in clean_ids])
M=len(models); K=len(clean_ids)
print('models',M,'items',K,flush=True)

rng=np.random.default_rng(0)
pack=rng.choice(K,50,replace=False)

tok=VocabV6Tokenizer(Path(os.environ.get('SIZEPRINT_VOCAB', ROOT.parent / 'model/v7/vocab.json')))
ck=torch.load(Path(os.environ.get('SIZEPRINT_CKPT', ROOT / '_runs/v10_full_mix_e2/best.pt')), map_location='cpu', weights_only=False)
model=build_model_v10_from_config(ck['config'],pad_id=0)
model.load_state_dict(ck['model_state']); model.eval()
print('model loaded',round(time.time()-t0,1),flush=True)

rows=[(i,int(j),RESP[i][j]) for i in range(M) for j in pack]
texts=[r[2] for r in rows]
feats=[]
for text in texts:
    enc=tok.encode_window(text); norm=enc['text_norm']
    feats.append((enc['head_ids'],enc['tail_ids'],build_numeric_struct_v8(norm,enc),detect_format_class(norm),detect_language_class(norm)))
print('featurized',len(feats),round(time.time()-t0,1),flush=True)

def collate(feats):
    mh=max(len(f[0]) for f in feats); mt=max(len(f[1]) for f in feats)
    B=len(feats)
    hid=torch.zeros(B,mh,dtype=torch.long); tid=torch.zeros(B,mt,dtype=torch.long)
    for i,f in enumerate(feats):
        if f[0]: hid[i,:len(f[0])]=torch.tensor(f[0],dtype=torch.long)
        if f[1]: tid[i,:len(f[1])]=torch.tensor(f[1],dtype=torch.long)
    st=torch.tensor([f[2] for f in feats],dtype=torch.float32)
    fm=torch.tensor([f[3] for f in feats],dtype=torch.long); lg=torch.tensor([f[4] for f in feats],dtype=torch.long)
    return hid,tid,st,fm,lg

preds=[]
bs=128
with torch.no_grad():
    for s in range(0,len(feats),bs):
        h,t,st,fm,lg=collate(feats[s:s+bs])
        out=model(h,t,st,fm,lg)
        preds.append(out['pred_b'].numpy())
preds=np.concatenate(preds)
P=preds.reshape(M,50)
logp=np.log10(np.array([p for _,p in models]))

def eval_pred(p):
    err=np.abs(p-logp); return float((err<=np.log10(2)).mean()*100), float(np.median(10**err))

med=np.median(np.log10(P),axis=1)
mean=np.mean(np.log10(np.clip(P,1e-6,None)),axis=1)
print('text median model-level w2 %.2f%% med_factor %.2f'%eval_pred(med),flush=True)
print('text mean   model-level w2 %.2f%% med_factor %.2f'%eval_pred(mean),flush=True)
np.save('/tmp/ikp_text_preds.npy', {'models':[m[0] for m in models],'params_b':[m[1] for m in models],'pack':pack.tolist(),'P':P,'logp':logp}, allow_pickle=True)
print('saved; elapsed',round(time.time()-t0,1),flush=True)
