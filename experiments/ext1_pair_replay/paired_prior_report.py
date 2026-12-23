from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda t:sha256(t.read_bytes()).hexdigest()
assert sha(d/'paired_prior-plan.md')=='56c96002e3233db5ce10d662641802c5bf09f6824bad27b7aa19904f6db74a90'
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
src,ids=np.unique(s,return_inverse=True);cy=g[src];assert (np.bincount(cy)==100).all()
mean=np.zeros((len(src),24));np.add.at(mean,ids,v[:,:,0]);mean/=np.bincount(ids)[:,None]
prior=(np.stack([mean[cy==c].sum(0) for c in range(25)])[cy]-mean)/99
np.testing.assert_allclose(prior.sum(1),1);order=np.argsort(prior,axis=1,kind='stable');t=np.take_along_axis(prior,order,1)
print('gap before after',np.mean(np.abs(t[:,:,None]-t[:,None,:]))*24/23,np.mean(t[:,1::2]-t[:,::2]))
k=order[ids[i]];diff=v[i]-v[j]
a0=np.take_along_axis(diff,k[:,:,None],axis=1).reshape(len(i),12,2,4)
within=(a0-a0.mean(2,keepdims=True)).reshape(len(i),24,4)
W=np.einsum('ndk,nhtd->nkht',within,np.take_along_axis(X,k[:,None,None,:],axis=3))*50
np.testing.assert_allclose(W[:,:,0,0],0);assert abs(within.sum(1)).max()<1e-10
for limit in [1.,.025]:
 sel=(gap<=limit)&(cnt.min(1)>0);c=y[i[sel]];srcs=s[i[sel]];wt=1/np.bincount(srcs)[srcs];den=boot@np.bincount(c,wt,minlength=25)
 print('limit',limit,sel.sum(),len(np.unique(srcs)))
 for h,name in enumerate(['R','B1','W0','joint']):
    for l,key in enumerate(['white','ink']):
        a=W[sel,h,l];bt=Z[sel,h,l]-a
        for lab,b in [('input',a[:,0]),('9',a[:,4]),('11',a[:,5]),('change',a[:,5]-a[:,4]),('between',bt[:,5])]:
            q=np.bincount(c,b*wt,minlength=25);lo,hi=np.quantile(boot@q/den,[.025,.975]);print(name,key,lab,'%.5f [%.5f,%.5f] %d/25'%(q.sum()/wt.sum(),lo,hi,sum(q>0)))
