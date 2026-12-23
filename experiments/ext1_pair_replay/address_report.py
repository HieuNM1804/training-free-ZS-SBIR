"""Sketch-only attention address probe with paired source-level controls."""
import numpy as np,hashlib,json
from pathlib import Path
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay';old=d.parent/'ext1-visual-error-audit/results'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
probe=np.load(d/'address.npz');z=np.load(old/'zero.npz');m=json.loads((old/'zero.json').read_bytes())
assert sha(old/'zero.npz')==m['sha256'] and m['seen']==0 and m['split']=='sketchy_1'
assert str(probe['code'])==sha(here.with_name('address.py')) and str(probe['sketch'])==m['tensors']['sketch'] and probe['err']<1e-6
n,row,shift,t,u,perm,noise=probe['values'].T
valid=(n>0)&(n<49);y=z['class_id'];src=z['source_id'];boot=np.random.default_rng(42).multinomial(25,np.full(25,1/25),5000)
def show(name,num,den):
    lo,hi=np.quantile((boot@num)/(boot@den),[.025,.975]);print(f'{name:24s} {num.sum()/den.sum():.6f} [{lo:.6f},{hi:.6f}]')
print('valid,err',valid.sum(),probe['err'])
for name,g in [('row variability',row),('destination shift',shift),('shuffle shift',noise),('TV actual',t),('TV uniform',u),('TV perm',perm),('actual minus uniform',t-u),('actual minus perm',t-perm)]:
    show(name,np.bincount(y,weights=g*valid),np.bincount(y,weights=valid))
v=100*np.column_stack([1-z['ap_p'][:,0],z['loss'].sum(1)[:,2]])
for name,g in [('TV',t),('excess TV',t-perm),('shift',shift)]:
    count=0;dt=np.zeros((25,2));den=np.zeros(25)
    for s in np.unique(src):
        ids=np.where((src==s)&valid)[0];i,j=ids[np.array(np.triu_indices(len(ids),1))];keep=(n[i]==n[j])&(g[i]!=g[j]);i,j=i[keep],j[keep]
        if not len(i):continue
        c=y[i[0]];den[c]+=1;count+=len(i);dt[c]+=(np.sign(g[i]-g[j])[:,None]*(v[i]-v[j])).mean(0)
    print(name,count,int(den.sum()));show(name+' deficit',dt[:,0],den);show(name+' A',dt[:,1],den)
