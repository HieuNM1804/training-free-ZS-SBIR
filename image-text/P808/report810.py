import csv,hashlib,numpy as np
from pathlib import Path
R=[['split','term','mean','lo','hi','n_pos_class']]
for k in range(2):
 z=np.load(f'p810{k}.npz');base=np.load(f'p809{k}.npz');assert z['code']==hashlib.sha256(Path('p810.py').read_bytes()).hexdigest() and np.array_equal(z['idx'],base['idx']);y=z['y'];n=int(y.max()+1);rng=np.random.default_rng(42);idx=rng.integers(n,size=(10000,n));a=z['scores'][:,0].astype(float)*100;d=z['details'];print('error',z['checks'],abs(a[:,:3]-base['scores'][:,0,:3]*100).max());dd,b,j,o,both,exact,rest,onlyden=a.T
 def report(name,x):
  num=np.bincount(y,weights=x);den=np.bincount(y);ci=np.percentile(num[idx].sum(1)/den[idx].sum(1),[2.5,97.5]);R.append([k+1,name,x.mean(),*ci,int((num>0).sum())]);print(name,np.round(R[-1][2:],4))
 for key,val in dict(DD=dd,P376=b,head=j,others=o,all=both,interaction=both-j-o+b,gain=both-b,recover=both-j,headmass=((exact-b)+(both-rest))/2,conditional=((rest-b)+(both-exact))/2,denalone=onlyden-b,logitshift=d[:,1],otherlogsum_shift=d[:,2],abs_before=abs(d[:,1]),abs_after=abs(d[:,1]+d[:,2]),reduce=abs(d[:,1])-abs(d[:,1]+d[:,2]),spread=d[:,3]-d[:,5]).items():report(key,val)
with open('joint810.csv','w',newline='')as f:csv.writer(f).writerows(R)
