#!/usr/bin/env python3
from pathlib import Path
import argparse, numpy as np, torch
from torch.utils.data import DataLoader, Subset
from tokenized_v8_data import TokenizedV8Dataset, collate_tokenized_v8
from model_v10 import build_model_v10_from_config
from model_v11 import build_model_v11_from_config
from model_v12 import build_model_v12_from_config
from model_v13 import build_model_v13_from_config
from model_v14 import build_model_v14_from_config

ap=argparse.ArgumentParser()
ap.add_argument('--ckpt',required=True); ap.add_argument('--data-dir',required=True); ap.add_argument('--out',required=True); ap.add_argument('--batch-size',type=int,default=64)
a=ap.parse_args()
ck=torch.load(a.ckpt,map_location='cpu',weights_only=False); cfg=ck['config']
ver=str(cfg.get('version','v10')).lower()
model=(build_model_v14_from_config(cfg,pad_id=0) if ver=='v14' else (build_model_v13_from_config(cfg,pad_id=0) if ver=='v13' else (build_model_v12_from_config(cfg,pad_id=0) if ver=='v12' else (build_model_v11_from_config(cfg,pad_id=0) if ver=='v11' else build_model_v10_from_config(cfg,pad_id=0))))); model.load_state_dict(ck['model_state']); model.eval()
ds=TokenizedV8Dataset(Path(a.data_dir)); vi=np.load(Path(a.data_dir)/'val_idx.npy')
loader=DataLoader(Subset(ds,vi.tolist()),batch_size=a.batch_size,shuffle=False,num_workers=0,collate_fn=collate_tokenized_v8)
ps=[]; fs=[]; os_=[]
with torch.no_grad():
    for b in loader:
        out=model(b['head_ids'],b['tail_ids'],b['struct_num'],b['format_ids'],b['language_ids'],b.get('family_ids'))
        ps.append(out['pred_b'].numpy()); fs.append(torch.softmax(out['aux_logits']['family'],-1).numpy())
        if 'open' in out['aux_logits']: os_.append(torch.softmax(out['aux_logits']['open'],-1).numpy())
np.savez(a.out,pred_b=np.concatenate(ps).astype(np.float32),family_probs=np.concatenate(fs).astype(np.float32),
         open_probs=np.concatenate(os_).astype(np.float32) if os_ else np.zeros((len(vi),2),np.float32),
         true_family=ds.family_ids[vi].astype(np.int64),true_b=ds.params_b[vi].astype(np.float32),val_idx=vi)
print('saved',a.out,'rows',len(vi),'family_acc',(np.concatenate(fs).argmax(1)==ds.family_ids[vi]).mean())
