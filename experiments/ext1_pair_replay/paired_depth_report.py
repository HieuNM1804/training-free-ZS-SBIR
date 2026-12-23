from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda t:sha256(t.read_bytes()).hexdigest()
assert sha(d/'paired_depth-plan.md')=='585f1983283b9059209f5b155038bab24fac7da9c479dcff855a9d4bd1e0f519'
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

u=np.load(d/'paired_depth.npz');assert u['code']==sha(p.with_name('paired_depth.py')) and u['err']<1e-5
np.testing.assert_array_equal(u['y'],y);np.testing.assert_array_equal(u['pairs'],np.stack([i,j],1))
X=u['dx'].astype(float)/46;A=u['wins'].mean(2);cnt=u['cnt'];assert X.shape==(35852,2,6,24) and not X[:,0,0].any()
assert not u['wins'][:,0,0,0].astype(int).__sub__(u['wins'][:,0,1,0]).any()
np.testing.assert_allclose(X.sum(3),0,atol=1e-10)
terms=np.concatenate((P[:,None],H[:,:3]/H[:,:3].sum(2,keepdims=True)),axis=1)
v=terms.transpose(0,2,1)[~own].reshape(len(y),24,4);Z=np.einsum('ndk,nhtd->nkht',v[i]-v[j],X)*50
print(u['gpu'],u['code'],sha(d/'paired_depth.npz'),u['err']);keep=[]
for bound in [1.,.025]:
 sel=(gap<=bound)&(cnt.min(1)>0);c=y[i[sel]];ids=s[i[sel]];w=1/np.bincount(ids)[ids];den=boot@np.bincount(c,w,minlength=25)
 print('limit',bound,sel.sum(),len(np.unique(ids)),'classes',len(set(c)))
 def stat(k,t):
    a=np.bincount(c,w*t,minlength=25);lo,hi=np.quantile((boot@a)/den,[.025,.975]);print(k,'%.5f [%.5f,%.5f] %d/25'%(a.sum()/w.sum(),lo,hi,sum(a>0)));return lo>0
 print('wins',np.round(100*np.average(A[sel],0,weights=w),4))
 for h,key in enumerate(['R','B1','W0','joint']):
    b,t=Z[sel,h].transpose(1,0,2);print(key,'white, ink',np.round(np.average(Z[sel,h],0,weights=w),5))
    for k,v0 in [('white',b[:,-1]),('half',b[:,-1]-.5*t[:,-1]),('diff',b[:,-1]-t[:,-1])]:
        passed=stat(key+' '+k,v0)
        if h<3 and k!='diff':keep.append(passed)
print('criterion',all(keep))
