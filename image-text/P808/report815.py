from pathlib import Path
import numpy as np,hashlib,csv,itertools
R=[['split','group','n','part','mass','mean_ap','share','lo','hi','min_loo','max_loo']]
for k in (0,1):
 z=np.load(f'p815{k}.npz');a=z['detail'];b=np.load(f'p812{k}.npz');assert z['code']==hashlib.sha256(Path('p815.py').read_bytes()).hexdigest() and all(np.array_equal(z[u],b[u])for u in ('y','ids','src','proof'));assert np.array_equal(a[:,[0,7,8,9]],b['detail'][:,[0,1,6,7]])
 v=a[:,:8]*100;d=v[:,7]-v[:,0];sg=np.sign(d);gap=np.abs(d);mass=a[:,10:16].reshape(-1,3,2).mean(2);assert np.allclose(mass.sum(1),1,atol=1e-5);same=a[:,8]==a[:,9];y=z['y'];n=y.max()+1;idx=np.random.default_rng(42).integers(n,size=(10000,n));s=np.zeros_like(mass)
 for perm in itertools.permutations(range(3)):
  g=0
  for j in perm:
   h=g+(1<<j);s[:,j]+=sg*(v[:,h]-v[:,g])/6;g=h
 assert np.allclose(s.sum(1),gap);print(k+1,'replay ok, min mass',z['checks'].min(),'gap',gap.mean(),'top32 overlap',a[:,-1].mean())
 for label,m in [('all',y>=0),('agree',same),('different',~same)]:
  den=np.bincount(y,weights=m*gap);db=den[idx].sum(1)
  for j,name in enumerate(['both','exclusive','neither']):
   num=np.bincount(y,weights=m*s[:,j]);nb=num[idx].sum(1);l=100*(num.sum()-num)/(den.sum()-den);r=[k+1,label,m.sum(),name,mass[m,j].mean(),s[m,j].mean(),100*num.sum()/den.sum(),*np.percentile(100*nb[db>0]/db[db>0],[2.5,97.5]),l.min(),l.max()];R.append(r);print(label,name,np.round(r[4:],3))
with open('fixed815.csv','w',newline='')as f:csv.writer(f).writerows(R)
