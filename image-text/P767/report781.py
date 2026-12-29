from pathlib import Path
import numpy as np,csv,hashlib,json
from scipy.stats import rankdata
out=[['split','stat','n','mean','lo','hi']]
for k,N in enumerate((17100,12552)):
 z=np.load(f'p780{k}.npz');D=Path('../P376');file=D/f'{k}.npz';ref=json.loads((D/'manifest.json').read_text())['sha256'];assert ref[file.name]==hashlib.sha256(file.read_bytes()).hexdigest();old=np.load(file);assert z['code']==hashlib.sha256(Path('p780.py').read_bytes()).hexdigest();ix=z['ids'];assert np.array_equal(ix,np.flatnonzero(old['scores'][:,1,2]==0));y,g=z['checks'].T;assert np.array_equal(y,old['y'][ix]);v=old['scores'][ix,0,2].astype(float);L=N-200;b=np.arange(1,L+1);base=np.mean(1/(b+200))+(g-1)/(L-1)*np.mean((b-1)/(b+200));h=z['detail'][:,5,1]/200;strong=v>=2*base;peak=h>.5;both=strong&peak;ap=z['ap'][:,3];c=np.unique(y);rng=np.random.default_rng(42);idx=rng.integers(0,len(c),(10000,len(c)))
 def add(name,x,q):
  r=np.array([[x[q&(y==i)].sum(),sum(q&(y==i))]for i in c]);a,n=r[idx].sum(1).T;b=a[n>0]/n[n>0];row=[k+1,name,int(q.sum()),x[q].mean(),*np.percentile(b,[2.5,97.5])];out.append(row);print(*row[:3],np.round(row[3:],3))
 r=[]
 for j in c:
  m=y==j;u=rankdata(h[m]);w=rankdata((v-base)[m]);
  if np.ptp(u)>0 and np.ptp(w)>0:r.append(np.corrcoef(u,w)[0,1])
 r=np.array(r);q=np.random.default_rng(42).integers(len(r),size=(10000,len(r)));out.append([k+1,'rho_macro',len(r),r.mean(),*np.percentile(r[q].mean(1),[2.5,97.5])]);print(out[-1]);print('counts',sum(strong),sum(peak),sum(both));allq=np.ones(len(y),bool)
 for name,x,sel in [('majority',peak,allq),('joint',both,allq),('cos_natural_joint',ap,both),('P376_joint',old['scores'][ix,k,2],both),('cos_natural_hit',z['p'][:,3]>0,both),('cos_overall',ap,allq)]:add(name,x*100,sel)
with open('results781.csv','w',newline='')as f:csv.writer(f).writerows(out)
