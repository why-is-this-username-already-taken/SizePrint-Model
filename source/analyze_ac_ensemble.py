#!/usr/bin/env python3
import numpy as np
z=np.load('_runs/ac_val_aux.npz')
t=np.log10(z['true_b'].astype(np.float64))
a=np.log10(z['pred_A'].astype(np.float64)); c=np.log10(z['pred_C'].astype(np.float64))
def met(p):
    e=np.abs(p-t); return float(e.mean()), float((e<=np.log10(2)).mean()*100), float((e<=np.log10(1.5)).mean()*100)
for name,p in [('A',a),('C',c),('mean50',0.5*(a+c))]:
    print(name,met(p))
best=(-1,None)
for w in np.arange(0.0,1.01,0.1):
    p=w*a+(1-w)*c; m=met(p)
    if m[1]>best[0]: best=(m[1],w,m)
    print(f'wA={w:.1f}',m)
print('BEST',best)
