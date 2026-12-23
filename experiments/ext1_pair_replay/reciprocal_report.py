"""Bidirectional redraw diagnostics under strictly frozen baseline ranks."""
import numpy as np, hashlib,json
from pathlib import Path
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
old=d.parent/'ext1-visual-error-audit/results'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
meta=json.loads((old/'zero.json').read_bytes());ref=json.loads((d/'replay-ext1.json').read_bytes())
assert meta['split']=='sketchy_1' and meta['seen']==0 and sha(old/'zero.npz')==meta['sha256']
z=np.load(old/'zero.npz');v=np.load(d/'reciprocal.npz');x=v['values'];pairs=v['pairs']
assert sha(d/'reciprocal.npz')=='91d92d78aff09d253370fd97482e06cdaf794ea2e0909572d206f55f8217504b'
assert v['code']==sha(here.with_name('reciprocal.py')) and all(v[k]==ref[k] for k in ['sketch','photo'])
assert x.shape==(35852,111) and np.isfinite(x).all()
i,j,s,y=pairs.T;src=z['source_id'];lab=z['class_id'];peer=z['peer_count'];n=len(src)
assert (i<j).all() and (src[i]==src[j]).all() and (lab[i]==y).all() and len(np.unique(i*n+j))==len(i)
assert np.array_equal(np.bincount(np.r_[i,j],minlength=n),peer)
a,b,pos,cell,raw,balanced,excess,both,null,la,lb=x[:,:11].T
ai,aj,fi,fj=np.split(x[:,11:],4,axis=1)
for w,val in [(ai,a),(aj,b)]:np.testing.assert_allclose(w.sum(1),val,atol=1e-11,rtol=0)
assert np.all((x[:,:6]>=0)) and (cell<=pos+1e-11).all() and (pos<=np.minimum(a,b)+1e-11).all()
A=z['loss'].sum(1)[:,2];mask=peer>0
for u,w,truth in [(a,b,A),(la,lb,1-z['ap_p'][:,0].astype(float))]:
    obs=np.bincount(np.r_[i,j],np.r_[u,w],minlength=n)[mask]/peer[mask]
    print('max query error',f'{abs(obs-truth[mask]).max():.3g}')
    np.testing.assert_allclose(obs,truth[mask],atol=1e-6,rtol=0)
print('shape',x.shape,'GPU',v['device'],'sources',len(np.unique(src[i])))
w=1/peer[i].astype(float);tot=a+b
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(name,val,den=tot):
    l=np.bincount(y,w*val);r=np.bincount(y,w*den)
    sample=(boot@l)/(boot@r)
    print(f'{name:33s}',*(f'{u:.7f}' for u in [l.sum()/r.sum(),*np.quantile(sample,[.025,.975])]))
counts=np.bincount(lab)
assert abs(100*(w@tot)/n-100*A.mean())<1e-9
vals=100*np.bincount(y,w*tot)
print('A points',*(f'{u:.7f}' for u in [vals.sum()/n,*np.quantile((boot@vals)/(boot@counts),[.025,.975])]))
show('pair balanced',2*np.minimum(a,b))
show('same p balanced',2*pos)
show('same p and rival balanced',2*cell)
show('same p and rival raw',2*balanced,raw)
show('A / independent sets',tot,null)
show('excess overlap / overlap',excess,both)
show('A in pairs within 1pt AP',tot*(abs(la-lb)<=.01))
show('A in pairs over 10pt AP',tot*(abs(la-lb)>.10))
show('within 1pt AP same p and rival',2*cell*(abs(la-lb)<=.01),tot*(abs(la-lb)<=.01))
rng=np.random.default_rng(42);halves=np.zeros((25,25),bool)
for k in range(25):halves[k,rng.permutation(np.delete(np.arange(25),k))[:12]]=True
flip=[];cost=[];wins=[]
for mask0 in (halves[y],~halves[y]):
    pred=np.sign(((fi-fj)*mask0).sum(1))
    held=((ai-aj)*~mask0).sum(1)
    flip.append(pred*held);cost.append(abs(held));wins.append(.5+.5*pred*np.sign(held))
show('predicted signed gap / A',sum(flip))
show('oracle abs gap / A',sum(cost))
show('gap recovered',sum(flip),sum(cost))
show('pair accuracy ties half',sum(wins)/2,np.ones(len(y)))
show('A on predicted harder side',.5*(tot+sum(flip)))
print('positive gap classes',sum(np.bincount(y,w*sum(flip))>0))


