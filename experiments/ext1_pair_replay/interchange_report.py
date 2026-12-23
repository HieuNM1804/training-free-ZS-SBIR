"""Attributions of the matched-source change in rival identity. Ext-1 only."""
from itertools import permutations
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'interchange-plan.md')=='90b1bb57826fd637a52025d4d2977589ed23701b4448be059b038a327eac7917'
f=np.load(d/'interchange.npz');r=np.load(d/'paired_rivals.npz');m=np.load(d/'paired_matched.npz');base=np.load(d/'radial_loss.npz')
assert f['code']==sha(p.with_name('interchange.py')) and f['base']==sha(p.with_name('radial.py'))
assert f['rivals']==sha(d/'paired_rivals.npz') and f['loss']==sha(d/'radial_loss.npz')
for k in ('photo','sketch'):np.testing.assert_array_equal(f[k],base[k])
y=r['y'];s=r['s'];g=r['g'];ap=m['ap'];x=f['x'];i,j=f['pairs'].T
np.testing.assert_array_equal(f['pairs'],np.load(d/'paired_depth.npz')['pairs'])
np.testing.assert_array_equal(x[:,[0,1,6,7],0],x[:,[0,1,6,7],1]);assert np.isfinite(x).all()
assert len(i)==35852 and np.all(s[i]==s[j]) and np.all(i<j)
np.testing.assert_allclose(x[:,[0,7],0,0],ap[f['pairs'],0],rtol=0,atol=2e-5)
n=np.bincount(g);H=r['count'][:,2]/(n[y,None]*n[None,:]);neg=np.arange(25)!=y[:,None]
from scipy.stats import rankdata
R=np.zeros_like(H);R[neg]=((rankdata(H[neg].reshape(len(y),24),axis=1)-1)/23).ravel()
P=base['x']/base['x'].sum(1,keepdims=True)
a=np.einsum('bkc,bc->bk',P[f['pairs']],(R[i]-R[j])*.5)
print('GPU',f['gpu'],'code',f['code'],'max loss error',f['err'],'max ordinal error',abs(a-x[:,[0,7],0,1]).max())
np.testing.assert_allclose(x[:,[0,7],0,1],a,rtol=0,atol=2e-5)
assert f['err']<2e-5
assert np.all(f['cost'][:,1]<=f['cost'][:,0]+1e-8)
print('matching cost reduction',1-f['cost'][:,1].sum()/f['cost'][:,0].sum())
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
shap=np.zeros((3,8));order=list(permutations(range(3)))
for perm in order:
    v=0
    for k in perm:
        shap[k,v]+=1/6;v+=1<<k;shap[k,v]-=1/6
np.testing.assert_allclose(shap.sum(0),[1,0,0,0,0,0,0,-1],atol=1e-14)
for t,key in [(1,'ordinal'),(0,'AP')]:
    dif=x[:,:,:,t].copy()
    if t==0:dif*=np.sign(ap[i,0]-ap[j,0])[:,None,None]
    phi=np.einsum('ab,nbk->nak',shap,dif)
    total=dif[:,0]-dif[:,7];np.testing.assert_allclose(phi.sum(1),total,rtol=0,atol=1e-12)
    for bound in (1.,.025):
        mask=abs(ap[i]-ap[j]).max(1)<=bound;c=y[i[mask]];ids=s[i[mask]]
        w=1/np.bincount(ids)[ids];den=boot@np.bincount(c,w,minlength=25);assert den.min()>0
        print(key,bound,mask.sum(),len(np.unique(ids)))
        def stat(z):
            u=np.bincount(c,w*z[mask],minlength=25);lo,hi=np.quantile(100*(boot@u)/den,[.025,.975]);return '%.5f [%.5f, %.5f] %d'%(100*u.sum()/w.sum(),lo,hi,(u>0).sum())
        print('total',stat(total[:,0]))
        for r,nm in enumerate('UDA'):
            for k,meth in enumerate('IH'):
                value=phi[:,r,k];print(nm,meth,stat(value),'minus half',stat(value-.5*total[:,k]))
            print(nm,'H-I',stat(phi[:,r,1]-phi[:,r,0]))
        for k,meth in enumerate('IH'):
            print('value minus attention',meth,stat(total[:,k]-2*phi[:,2,k]))
