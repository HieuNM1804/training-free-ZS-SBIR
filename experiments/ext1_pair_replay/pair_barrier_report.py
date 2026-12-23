from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda t:hashlib.sha256(t.read_bytes()).hexdigest()
assert sha(d/'pair_barrier-plan.md')=='08fe732a7d6dbbc18e47d2a21d7adc6e58cde394985988ceff0c81c348f93943'
a=np.load(d/'pair_barrier.npz');z=a['x'];b=np.load(d/'matched_read.npz');x=b['x'];y=np.load(d/'word_collision.npz')['y']
assert a['code']==sha(p.with_name('pair_barrier.py')) and z.shape==(14179,25) and a['err']<1e-7 and np.isfinite(z).all()
for k in ('cache','evaluator'):assert a[k]==b[k]
np.testing.assert_array_equal(z[:,[10,11,12,14,22,24]],x[:,[4,5,6,8,12,20]])
assert np.max(abs(z[:,17]-x[:,14]))<1e-8
u=z[:,:5]*100;assert u.min()>=0 and abs(u[:,:4].sum(1)+x[:,20]*100-100).max()<.0001
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);N=np.bincount(y)
print(a['gpu'],a['err'],'counts',z[:,5:10].sum(0).astype(int))
def show(key,v):
 t=np.bincount(y,v);ci=np.quantile((w@t)/(w@N),[.025,.975]);print(key,'%.6f [%.6f %.6f] %d/25'%(v.mean(),*ci,(t>0).sum()))
for k,v in enumerate(u.T):show(k,v)
show('blocked',u[:,1]+u[:,2]);show('blocked-none',u[:,1]+u[:,2]-u[:,3]);show('ink-none',u[:,1]-u[:,3]);print('shares',u.mean(0)/u[:,:4].sum(1).mean())
f=z[:,12]>z[:,13];m=z[:,14]>z[:,15];assert (f==(x[:,6]>x[:,7])).all()
for lab,h in [('ok',~f&~m),('new',~f&m),('fixed',f&~m),('both',f&m),('rival changed only',f&m&(z[:,14]<z[:,16]))]:
 print(lab,h.sum(),np.round(x[h,20:22].mean(0)*100,5))
new=~f&m;fix=f&~m;both=f&m;bar=z[:,17]<-1e-5;free=z[:,18]>1e-5
for lab,h in [('new',new),('fixed',fix),('persist-prefix',both&(z[:,17]>1e-5)),('persist-order',both&bar&free),('persist-none',both&(z[:,18]<-1e-5)),('persist-edge',both&~((z[:,17]>1e-5)|(bar&free)|(z[:,18]<-1e-5)))]:
 print(lab,h.sum())
 if not np.any(h):continue
 v=np.flatnonzero(h);gap=x[:,13]-x[:,12] if lab=='new' else x[:,11]-x[:,10];q=v[np.argsort(gap[v],kind='stable')[len(v)//2]]
 i,j=x[q,[0,3]].astype(int);print(q,b['q'][q],b['p'][i],b['p'][j])
 print('ranks',x[q,6:10].astype(int),'scores',np.round(x[q,10:14],6),'shared i,h',np.round(x[q,[15,29]],6))
 print('maxPrefix maxPatch maxInk indexPatch prefixSize',np.round(z[q,17:22]+[0,0,0,0,1],6),'AP',np.round(x[q,20:22]*100,3))
 print('margin gains i j',np.round(x[q,12:14]-x[q,10:12],6))
print('new shared i wins',(new&(x[:,15]>1e-5)).sum(),'new shared h wins',(new&(x[:,29]>1e-5)).sum())
assert not (new&bar).any()
