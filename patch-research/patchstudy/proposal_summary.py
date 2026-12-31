from send import run,R
import csv,io
src='''import numpy as np,hashlib
from pathlib import Path as _R
def _prop(j):
 d=_R('/content/fp80_b32/patchstudy');f=d/f'propose_{j}.npz';log=(d/'propose.log').read_text();assert hashlib.sha256(f.read_bytes()).hexdigest() in log
 z=np.load(f);a=z['ap'].astype(float);n=len(a);g=np.unique(z['y'],return_inverse=True)[1];k=g.max()+1;w=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000);den=w@np.bincount(g);fp=a[:,0];t=z['extra'][:,:12]
 def row(key,x):
  best=x.mean(0).max();upper=np.maximum(x.max(1),fp);u=upper-fp;ci=np.quantile(w@np.bincount(g,weights=u)/den,[.025,.975]);print(j,key,n,x.mean(),best,upper.mean(),*ci,np.mean([len(set(row)) for row in t]),sep=',')
 for i,name in enumerate(z['names'][:6]):row(name,a[:,i:i+1])
 for i,name in enumerate(['rank','shared_head','top_head','one_changed','one_centered']):row(name,a[:,6+12*i:18+12*i])
for _j in '12':_prop(_j)'''
out=run(src,'Query level head controls');assert len(out.strip().splitlines())==22
print(out);(R/'proposal_summary.csv').write_text('split,key,n,mean,best_fixed,oracle_fp_or_set,gain_low,gain_high,unique_peaks\n'+out,encoding='utf-8')
