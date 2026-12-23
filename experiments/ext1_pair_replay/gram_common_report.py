from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'gram_common-plan.md')=='2e7b7c5bf29418d625cb892e59bc8e78b2e525ce9310d9c8fc731de70bb86ba6'
r=np.load(d/'gram_common.npz');z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz');b=np.load(d/'basis.npz')
assert r['code']==sha(p.with_name('gram_common.py')) and r['ref']==sha(d/'basis.npz') and r['bl']==b['bl']
x=r['x'];u=r['pair'];y=z['class_id'];n=np.bincount(y);ng=np.bincount(z['photo_class']);ap=1-x.sum(2)
ref=np.column_stack([z['ap_p'][:,0],b['x'][0,:,1:,0]]);err=abs(ref-ap.T).max(0)
print(sha(d/'gram_common.npz'),r['gpu'],err,100*ap.mean(1));print('pair',100*u.mean(2))
assert err.max()<1e-5 and u.shape==(3,2,14179) and not x[:,np.arange(len(y)),y].any()
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(key,v):
    a=np.bincount(y,weights=100*v);ci=np.quantile((w@a)/(w@n),[.025,.975]);print(key,'%.6f [%.6f, %.6f] %d'%(a.sum()/len(y),*ci,(a>0).sum()))
for a,c in [(0,2),(0,1),(1,2)]:
    print('FgA'[a]+' to '+'FgA'[c]);diff=x[a]-x[c];total=diff.sum(1);show('total',total)
    for nm,v in zip(('rank','match'),u[c]-u[a]):show(nm,v)
    for nm,src in [('F',x[0]),('per',x[0]/ng),('g',x[1])]:
        row=np.stack([src[y==k].mean(0) for k in range(25)]);elsewhere=(row.sum(0)-row)/23;np.fill_diagonal(elsewhere,-np.inf)
        selected=np.argsort(-elsewhere,axis=1)[:,:6];h=np.take_along_axis(diff,selected[y],axis=1).sum(1)
        for key,v in zip(('high','rest','high-half'),(h,total-h,h-.5*total)):show(nm+' '+key,v)
