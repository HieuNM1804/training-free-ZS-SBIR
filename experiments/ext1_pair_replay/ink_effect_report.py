"""Matched ink vs flat contrast before and after fixed-prefix routing, no retrieval."""
from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
assert hashlib.sha256((d/'ink_vote.npz').read_bytes()).hexdigest()=='72e12c7af993a99a4f74dc9b0bf9e3e7354738d0ea2f6b33f6fad38fba74c931'
x=np.load(d/'ink_vote.npz')['x'];m=np.load(d/'euclid.npz')['ratio'];z=np.load(d/'flat_label.npz');y=z['cls'];s=z['ids']
i,j,_,_=np.load(d/'reciprocal.npz')['pairs'].T;b=x[:,1,0];w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
assert len(i)==35852 and (s[i]==s[j]).all()
for mask in [i!=j,b[i]==b[j]]:
    l=i[mask];r=j[mask];ids=s[l];c=y[l];_,k=np.unique(ids,return_inverse=True)
    wt=1/np.bincount(k)[k];den=np.bincount(c,weights=wt);print('pairs',len(l),'sources',len(np.unique(ids)))
    for t in (1,0):
        side=np.sign(m[l,t]-m[r,t]);print('order','NF'[t])
        def show(label,v):
            h=np.bincount(c,weights=wt*side*(v[l]-v[r]));ci=np.quantile((w@h)/(w@den),[.025,.975]);print(label,'%.7f [%.7f, %.7f] positive %d/25'%(h.sum()/den.sum(),*ci,(h>0).sum()))
        for name,v in [('ink',x[:,0]),('flat',x[:,1]),('ink minus flat',x[:,0]-x[:,1])]:
            before,after=v[:,6],v[:,2];show(name+' before',before);show(name+' after',after);show(name+' change',after-before);show(name+' before minus half after',before-.5*after)
