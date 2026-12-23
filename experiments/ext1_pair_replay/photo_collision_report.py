from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'photo_collision-plan.md')=='bf4d02c1e8493b9680bc07b10978424e9d8bad095a8390f696d564e1ef7b59ff'
r=np.load(d/'photo_collision.npz');v=np.load(d/'word_collision.npz');x=r['x'];i,j=r['pairs'].T;s=v['src'];q=v['qt'];c=v['y'][i]
assert r['code']==sha(p.with_name('photo_collision.py')) and r['gram']==sha(p.with_name('ref_bilinear.py')) and r['err']<1e-5
assert x.shape==(3,2,35852,3) and (s[i]==s[j]).all() and (i<j).all() and len(set(zip(i,j)))==len(i)
print(sha(d/'photo_collision.npz'),r['gpu'],r['err'])
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(k,val):
    ci=np.quantile(val[1:],[.025,.975]);print(k,'%.7f [%.7f, %.7f]'%(val[0],*ci))
for name,m in [('all',i<j),('same word',q[i]==q[j])]:
    cnt=np.bincount(s[i[m]]);a=1/cnt[s[i[m]]];n=np.bincount(c[m],weights=a);W=np.vstack([np.ones((1,25)),w]);print(name,m.sum(),np.count_nonzero(cnt))
    for t,label in enumerate(('negative','positive')):
        print(label);z=np.zeros((25,3,3));np.add.at(z,c[m],a[:,None,None]*x[:,t][:,m].transpose(1,0,2))
        B=(W@z.reshape(25,9)/(W@n)[:,None]).reshape(-1,3,3);H=B[:,0];R=H-B[:,2]
        for k,u in zip(('identity','class','class plus word'),B.transpose(1,0,2)):show(k+' x 1e6',u[:,0]*1e6)
        show('residual x 1e6',R[:,0]*1e6);show('fraction',R[:,0]/H[:,0]);show('cos',H[:,0]/np.sqrt(H[:,1]*H[:,2]));show('conditional cos',R[:,0]/np.sqrt(R[:,1]*R[:,2]))
