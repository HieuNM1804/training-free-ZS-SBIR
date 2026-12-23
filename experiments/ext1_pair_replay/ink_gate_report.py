from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(d/'ink_gate-plan.md')=='f3070492ed54a575e0baf095df825ba3b9576de558da0a6855328ac830031d7f'
r=np.load(d/'ink_gate.npz');a=np.load(d/'ink_write.npz');z=np.load(d/'flat_label.npz');m=np.load(d/'euclid.npz')
assert r['code']==sha(here.with_name('ink_gate.py')) and r['ref']==sha(d/'ink_write.npz') and r['err']<1e-5
x=r['x'].astype(float);assert x.shape==(14179,2,2,9) and np.isfinite(x).all()
ref=a['x'][...,0];err=max(np.max(np.abs(x[...,ks].sum(-1)-ref)) for ks in [[0],[1,2,3,4],[1,2,5,6],[2,7,8]])
assert err<1e-5 and r['cache']==a['cache']
print(sha(d/'ink_gate.npz'),r['gpu'],r['err'],err)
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
   total,paper,bias,zfirst,gsecond,zsecond,gfirst,odd,even=np.moveaxis(x[hi,:,k]-x[lo,:,k],-1,0)
   signal=(zfirst+zsecond)/2;gate=(gfirst+gsecond)/2
   for key,val in [('total',total),('paper',paper),('bias',bias),('input',signal),('gate',gate),('G-I',gate-signal),('G-I input_first',gsecond-zfirst),('G-I gate_first',gfirst-zsecond),('odd',odd),('even',even)]:
    for j0,term in enumerate((val.sum(1),val[:,0],val[:,1])):show(f'{name} {key} {j0}',term)
