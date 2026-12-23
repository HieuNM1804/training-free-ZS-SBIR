from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'ink_write-plan.md')=='a5b34d1656ddf3bbea625fe7840360faefbcbe6714c397f7995b398944177394'
r=np.load(d/'ink_write.npz');a=np.load(d/'ink_depth.npz');z=np.load(d/'flat_label.npz');m=np.load(d/'euclid.npz')
assert r['code']==sha(here.with_name('ink_write.py')) and r['ref']==sha(d/'ink_depth.npz') and r['err']<1e-5
x=r['x'].astype(float);assert x.shape==(14179,2,2,4) and np.isfinite(x).all()
err=abs(x[:,:,:,0]-a['x'][...,1][:,[20,22]]+a['x'][...,1][:,[19,21]]).max();assert err<1e-5
print(sha(d/'ink_write.npz'),r['gpu'],r['err'],err)
y=z['cls'];s=z['ids'];i,j,_,_=np.load(d/'reciprocal.npz')['pairs'].T
b=np.load(d/'ink_vote.npz')['x'][:,1,0];w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
assert (s[i]==s[j]).all() and len(i)==35852
for h in [i!=j,b[i]==b[j]]:
 l=i[h];u=j[h];cid=y[l];_,g=np.unique(s[l],return_inverse=True);q=1/np.bincount(g)[g];den=np.bincount(cid,weights=q,minlength=25)
 print('pairs/sources',len(l),len(np.unique(g)))
 for v in [1,0]:
  mask=m['ratio'][l,v]>m['ratio'][u,v];print('order','NF'[v]);lo=np.where(mask,u,l);hi=np.where(mask,l,u)
  def show(key,t):
   n=np.bincount(cid,weights=q*t,minlength=25);ci=np.quantile((w@n)/(w@den),[.025,.975]);print(key,'%.7f [%.7f, %.7f] positive %d/25'%(n.sum()/den.sum(),*ci,(n>0).sum()))
  for k,name in enumerate(['ink','flat']):
   p=x[:,:,k,0];T=p[hi]-p[lo];U=x[hi,:,k,3]-x[lo,:,k,3]
   for idx,key in [(1,'mean'),(2,'pool')]:
    N=x[:,:,k,idx];C=p/np.where(N>0,N,1);D=(C[hi]-C[lo])*(N[hi]+N[lo])*.5;L=(N[hi]-N[lo])*(C[hi]+C[lo])*.5
    np.testing.assert_allclose(D+L,T,atol=1e-10)
    for col,arr in zip(('total','direction','length','D-L','unit'),(T,D,L,D-L,U)):
     for j0,val in enumerate((arr.sum(1),arr[:,0],arr[:,1])):show(f'{name} {key} {col} {j0}',val)
