from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda t:sha256(t.read_bytes()).hexdigest()
assert sha(d/'paired_stage-plan.md')=='7290aa6435c46cd28352eaec10c9085419fe022bc65a677c715fc272be8e0a71'
r=np.load(d/'paired_rivals.npz');m=np.load(d/'paired_matched.npz');f=np.load(d/'radial_loss.npz');y=r['y'];s=r['s'];g=r['g'];ap=m['ap']
assert r['code']==sha(p.with_name('paired_rivals.py')) and r['base']==m['code'] and r['err']<1e-5
for key in ['y','g','s','tokens']:np.testing.assert_array_equal(r[key],m[key])
np.testing.assert_array_equal(y,f['y']);np.testing.assert_allclose(r['ap'],ap[:,1:],rtol=0,atol=4e-7)
counts=r['count'];n=np.bincount(g);H=counts/(n[y,None,None]*n[None,None,:]);own=np.arange(25)[None,:]==y[:,None]
assert H.shape==(14179,4,25) and H.min()>=0 and H.max()<=1
assert np.all(H[:,3]<=H[:,2]) and np.all(H[:,2]<=H[:,:2].min(1)) and not H.transpose(0,2,1)[own].any()
loss=f['x'].sum(1);np.testing.assert_allclose(loss,1-ap[:,0],atol=1.e-10);P=f['x']/loss[:,None]
i,j=m['pairs'].T.astype(int);sel=i<j;i,j=i[sel],j[sel];assert len(i)==35852 and (s[i]==s[j]).all()
gap=abs(ap[i]-ap[j]).max(1);boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
print(r['gpu'],r['code'],sha(d/'paired_rivals.npz'),'max AP',abs(r['ap']-ap[:,1:]).max(0))
print('photo pairs',sum((n[y]*(len(g)-n[y])).astype(np.int64)))

u=np.load(d/'redraw_peak.npz');v=u['x'];assert u['code']==sha(p.with_name('redraw_peak.py')) and u['err']<1.e-5
assert v.shape==(len(y),5,25) and np.isfinite(v).all()
rank=np.zeros_like(v,dtype=float)
for t in range(5):
    z=v[:,t][~own].reshape(-1,24)
    a=(z[:,:,None]>z[:,None,:]).sum(2);b=(z[:,:,None]==z[:,None,:]).sum(2)
    rank[:,t][~own]=((a+.5*(b-1))/23).ravel()
np.testing.assert_allclose(rank.sum(2),12)
assert H.sum(2).min()>0
terms=np.concatenate((P[:,None],H[:,:3]/H[:,:3].sum(2,keepdims=True)),axis=1)
np.testing.assert_allclose(terms.sum(2),1)
Z=np.einsum('nkd,ntd->nkt',terms[i]-terms[j],rank[i]-rank[j])*50
assert Z.shape==(35852,4,5)
keep=[]
for bound in [1.,.05,.025]:
    mask=gap<=bound;c=y[i[mask]];ids=s[i[mask]];w=1/np.bincount(ids)[ids]
    print('limit',bound,sum(mask),len(np.unique(ids)))
    D=boot@np.bincount(c,w,minlength=25);assert min(D)>0
    for h,key in enumerate(['R','B1','W0','joint']):
        z=Z[mask,h];a,t,b,u=np.diff(z,axis=1).T
        print(key,'stages',np.round(np.average(z,0,weights=w),5))
        vals=[z[:,0],a,t,b,u,z[:,4]-z[:,0],t+u-a-b]
        for name,q in zip(['start','A10','M10','A11','M11','end-start','MLP-attn'],vals):
            n0=np.bincount(c,q*w,minlength=25);lo,hi=np.quantile((boot@n0)/D,[.025,.975]);print(key,name,'%.5f [%.5f, %.5f] %d/25'%(n0.sum()/w.sum(),lo,hi,(n0>0).sum()))
            if bound!=.05 and h<3 and name in ('end-start','MLP-attn'):keep.append(lo>0)
print('MLP criterion',all(keep))
