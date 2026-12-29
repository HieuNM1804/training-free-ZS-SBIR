from pathlib import Path
import hashlib,csv,numpy as np
R=[['split','term','diff','lo','hi','loo_min','loo_max']]
for k in range(2):
 z=np.load(f'p834{k}.npz');b=np.load(f'../P808/p825{k}.npz');assert all(np.array_equal(z[f],b[f])for f in ['ids','src','proof','y']);a=z['detail'];o=b['detail'];assert np.array_equal(a[:,:2],o[:,:2]);y=z['y'].repeat(2);m=o[:,5]==1;n=y.max()+1;ix=np.random.default_rng(42).integers(n,size=(10000,n))
 for name,x in [('more_hits',a[:,9]-a[:,10]),('missed',100*(a[:,1]-a[:,2])),('gap_noC',100*(a[:,2]-a[:,4]))]:
  def boot(s):
   u=np.bincount(y,weights=x*s);d=np.bincount(y,weights=s);return np.r_[u.sum()/d.sum(),(u.sum()-u)/(d.sum()-d),u[ix].sum(1)/d[ix].sum(1)]
  t=boot(m)-boot(~m);assert np.isfinite(t).all();row=[k+1,name,t[0],*np.percentile(t[n+1:],[2.5,97.5]),min(t[1:n+1]),max(t[1:n+1])];R.append(row);print(row[:2],np.round(row[2:],3))
with open('contrast838.csv','w',newline='')as f:csv.writer(f).writerows(R)
