# Only run in evaluator after all samples and ranks have been committed.
from pathlib import Path
import json, numpy as np,hashlib,time

def measure(rp,ref):
    assert (rp/'done.json').exists()
    y=np.asarray(ref)
    assert len(y)==25 and (y>=0).sum()==23
    def extract(v,c):
        hit=(v[...,:10]==y[c,None,None,None]);top1=hit[...,0];top10=hit.any(-1)
        assert np.all(top10>=top1) and not np.any(top10[y[c]<0])
        return dict(y=c.astype(np.uint8),h=np.packbits(np.stack([top1,top10],1).reshape(len(c),-1),axis=1),r=v[:,1 if len(c)==17100 else 0,2,10],other=v[:,1 if len(c)==17100 else 0,0,10])
    p=np.load(rp/'P.npz');q=[np.load(f)for f in sorted(rp.glob('q*.npz'))]
    a=extract(p['v'],p['y']);b=extract(np.concatenate([f['v']for f in q]),np.concatenate([f['y']for f in q]));assert [len(g['y']) for g in [a,b]]==[17100,14179]
    res={k+j:u for k,g in [('p',a),('q',b)]for j,u in g.items()}
    res['times']=np.quantile(np.concatenate([f['t']for f in q]),[.5,.95,.99]);np.savez_compressed(rp/'measured.npz',**res)
