from report842 import load,pairs,read,np,csv
from pathlib import Path
R=[['split','metric','pairs','mean','lo','hi','pct_tie','positive_cls']]
for k in range(2):
 t,y,r,dd,metric,keep,a=load(k);n=int(y.max())+1;ix=np.random.default_rng(42).integers(n,size=(10000,n));i,j,h=pairs(t,y,r);m=r[i]>32;i,j,h=i[m],j[m],h[m];den=np.bincount(y[i],h,minlength=n);db=den[ix].sum(1);delta=dd[::-1,i]-dd[::-1,j]
 g=read(437,f'{k}.npz')['near'];p=np.load(f'../P478/top{k}.npz');print('match',np.mean(t==p['h']),p['p'].min(),p['p'].max());assert np.array_equal(t,p['h'])
 def tally(name,s):
  s=np.atleast_2d(s).astype(float);d=np.sign(s[:,i]-s[:,j]);num=np.bincount(y[i],h*(delta*d).mean(0),minlength=n);b=num[ix].sum(1);ci=np.percentile(b[db>0]/db[db>0],[2.5,97.5]);row=[k+1,name,len(i),num.sum()/den.sum(),*ci,100*np.average((d==0).mean(0),weights=h),int((num>0).sum())];R.append(row);print(*row[:3],np.round(row[3:],4))
 def score(e):
  q=t[:,1:];links=e[q][:,:,None]==q[:,None,:];return np.triu(links|links.transpose(0,2,1),1).sum((1,2))
 def context(m):
  assert m.sum(1).min()>0;return (a*m[None]).sum(2)/m.sum(1)
 tally('context',metric);tally('lower16',context(keep&(np.arange(32)>=16)));tally('uncertain',1.-p['p'][:,0]);tally('edges',score(g));v=np.random.default_rng(42).permutation(len(g));tally('perm',score(v[g[v.argsort()]]));tally('label',-r.astype(float));
with open('sensitivity843.csv','w',newline='')as f:csv.writer(f).writerows(R)
