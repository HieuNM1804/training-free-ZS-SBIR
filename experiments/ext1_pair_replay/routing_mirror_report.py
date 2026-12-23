from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay';sha=lambda t:hashlib.sha256(t.read_bytes()).hexdigest()
assert sha(d/'routing_mirror-plan.md')=='b3bcfd042c9bdbab00a41f59d7c2d316b512adff069817c5bcdc017993be2186'
a=np.load(d/'routing_mirror.npz');b=np.load(d/'routing_value.npz');c=np.load(d/'matched_read.npz');x=a['x'];y=np.load(d/'word_collision.npz')['y']
assert a['code']==sha(p.with_name('routing_mirror.py')) and a['evaluator']==b['evaluator'] and x.shape==(14179,5,10) and np.isfinite(x).all() and a['angle']<1e-6
hist=np.load(d/'pair_barrier.npz')['x'];J=np.load(d/'cross_distractor.npz')['j']
np.testing.assert_array_equal(c['x'][:,4],J);np.testing.assert_array_equal(hist[:,10],J)
np.testing.assert_array_equal(x[:,0,6:8],hist[:,12:14]);np.testing.assert_array_equal(c['x'][:,0],np.load(d/'word_collision.npz')['src'])
common=J==c['x'][:,3];np.testing.assert_array_equal(x[common,0,6:8],c['x'][common,6:8]);print('different reference',(~common).sum())
np.testing.assert_array_equal(x[:,[0,1,3],4].T,b['x'][:3,:,0]);np.testing.assert_allclose(x[:,[0,1,3],5].T,b['cost'][:3],atol=1e-9)
fix,new,c0,c1,ap,cost=(x[:,:,:6]*100).transpose(2,1,0)
assert max(abs(c0+fix+ap[0]-100).max(),abs(c1+new+ap-100).max())<.0001
N=np.bincount(y);w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(lab,v):
 t=np.bincount(y,v);ci=np.quantile((w@t)/(w@N),[.025,.975]);print(lab,'%.6f [%.6f %.6f] %d/25'%(v.mean(),*ci,(t>0).sum()))
print(a['gpu'],a['angle']);print('fix new shared AP cost',np.array([t.mean(1) for t in (fix,new,c0-c1,ap,cost)]).T)
ok=x[:,:,6]<x[:,:,7]
for k,sign in [(1,-1),(3,1)]:
 print('sketch' if k==1 else 'photo');u=ap[k]-ap[0];v=ap[k+1]-ap[0]
 show('odd AP',(u-v)/2);show('even AP',(u+v)/2);u1=sign*(cost[0]-cost[k]);v1=sign*(cost[0]-cost[k+1]);show('aligned odd',(u1-v1)/2);show('aligned even',(u1+v1)/2);show('odd-even',-v1)
 h=np.flatnonzero((ok[:,0]&~ok[:,k]) if k==1 else (~ok[:,0]&ok[:,k]));i=h[np.argsort(u[h],kind='stable')[len(h)//2]];j,g=c['x'][i,[0,4]].astype(int);print('case',len(h),i,c['q'][i],c['p'][j],c['p'][g]);print(x[i,[0,k,k+1],4:]);print('dAP',u[i])
