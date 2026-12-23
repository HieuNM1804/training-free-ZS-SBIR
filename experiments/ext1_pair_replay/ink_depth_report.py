from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'ink_depth-plan.md')=='1797bbcdbcaadce9d4f3e8b23a3e50fd72487e441af8ce87486533198d5b7ee4'
r=np.load(d/'ink_depth.npz');a=np.load(d/'ink_vote.npz');z=np.load(d/'flat_label.npz');m=np.load(d/'euclid.npz')
assert r['code']==sha(here.with_name('ink_depth.py')) and r['ref']==sha(d/'ink_vote.npz') and r['err']<1e-5
x=r['x'].astype(float);assert x.shape==(14179,23,2,2) and np.isfinite(x).all()
err=abs(x[:,-1]-a['x'][:,:,6,None]).max();assert err<1e-5
print(sha(d/'ink_depth.npz'),r['gpu'],r['err'],err)
y=z['cls'];s=z['ids'];i,j,_,_=np.load(d/'reciprocal.npz')['pairs'].T
b=a['x'][:,1,0];w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
assert (s[i]==s[j]).all() and len(i)==35852
for h in [i!=j,b[i]==b[j]]:
 l=i[h];u=j[h];cid=y[l];_,g=np.unique(s[l],return_inverse=True);q=1/np.bincount(g)[g];den=np.bincount(cid,weights=q,minlength=25)
 print('pairs/sources',len(l),len(np.unique(g)))
 for v in [1,0]:
  mask=m['ratio'][l,v]>m['ratio'][u,v];assert np.all(m['ratio'][l,v]!=m['ratio'][u,v]);print('order','NF'[v])
  lo=np.where(mask,u,l);hi=np.where(mask,l,u)
  for k,mode in enumerate(['state','linear']):
   print(mode)
   def show(key,t):
    a,b1=t[hi],t[lo];n=np.bincount(cid,weights=q*(a-b1),minlength=25);ci=np.quantile((w@n)/(w@den),[.025,.975]);print(key,'%.7f %.7f delta %.7f [%.7f, %.7f] positive %d/25'%(np.average(a,weights=q),np.average(b1,weights=q),n.sum()/den.sum(),*ci,(n>0).sum()))
   for id_,nm in enumerate(['ink','flat','ink-flat']):
    t=x[:,:,id_,k] if id_<2 else x[:,:,0,k]-x[:,:,1,k]
    if id_==0 and v==1 and len(l)>3000:
     for p in range(23):show('stage'+str(p),t[:,p])
    A=t[:,19]-t[:,18]+t[:,21]-t[:,20];M=t[:,20]-t[:,19]+t[:,22]-t[:,21]
    for tag,val in zip(('finish','late','attn','mlp','late-half','mlp-attn'),(t[:,22],A+M,A,M,A+M-.5*t[:,22],M-A)):show(nm+tag,val)
