from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda t:sha256(t.read_bytes()).hexdigest()
assert sha(d/'paired_rivals-plan.md')=='97a8115b60f49426c3c707f683a06bbf8d2169444a086312e3e75559c7bca156'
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

# One observation per unordered pair. Leave the true class out of midranks.
truth=~own
assert (P[own]==0).all() and (s[i]==s[j]).all()
DP=(P[i]-P[j])*.5
assert np.abs(DP.sum(1)).max()<1.e-9
ranked=np.zeros_like(H);cond=np.zeros_like(H)
for h in range(4):
    neg=H[:,h][truth].reshape(len(y),24)
    lt=(neg[:,:,None]>neg[:,None,:]).sum(2);eq=(neg[:,:,None]==neg[:,None,:]).sum(2)
    ranks=(lt+.5*(eq-1))/23
    np.testing.assert_allclose(ranks.mean(1),.5)
    ranked[:,h][truth]=ranks.ravel()
    den=neg.sum(1,keepdims=True)
    cond[:,h][truth]=np.divide(neg,den,out=np.full_like(neg,1/24),where=den>0).ravel()
    print('zero joint mass rows',h,np.sum(den==0))
metrics={}
for nm,U in [('raw',H),('share',cond),('rank',ranked)]:
    for k,tag in enumerate(['B1','W0','joint','strict']):
        m=U[:,k];z=np.sum(DP*(m[i]-m[j]),1);metrics[nm+' '+tag]=z
        centered=m-(m.sum(1)/24)[:,None]
        np.testing.assert_allclose(z,np.sum(DP*(centered[i]-centered[j]),1),rtol=0,atol=1.e-10)
for bound in [1.,.05,.025]:
    mask=gap<=bound;c=y[i[mask]];ids=s[i[mask]];print('limit',bound,sum(mask),len(np.unique(ids)))
    for tag,w in [('source',1/np.bincount(ids)[ids]),('loss',(loss[i[mask]]+loss[j[mask]])/(np.bincount(s)[ids]-1))]:
        den=boot@np.bincount(c,w,minlength=25);assert den.min()>0
        for nm,z in metrics.items():
            t=np.bincount(c,w*z[mask],minlength=25);lo,hi=np.quantile(100*(boot@t)/den,[.025,.975]);print('%s %s %.6f [%.6f, %.6f] %d/25'%(tag,nm,100*t.sum()/w.sum(),lo,hi,(t>0).sum()))
