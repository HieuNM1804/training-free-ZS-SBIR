from report842 import np, csv, load, pairs, read
from pathlib import Path
rows=[['split','rule','measure','pairs','coverage','mean','lo','hi','positive_cls']]
for k in (0,1):
 t,y,r,dd,metric,keep,a=load(k);i,j,h=pairs(t,y,r);m=r[i]>32;i,j,h=i[m],j[m],h[m]
 n=int(y.max())+1;ix=np.random.default_rng(42).integers(n,size=(10000,n));group=y[i];den=np.bincount(group,h,minlength=n);db=den[ix].sum(1)
 g=read(437,f'{k}.npz')['near'];v=np.arange(len(g));labels=v.copy()
 while True:
  z=labels.copy();np.minimum.at(labels,g,z);np.minimum.at(labels,v,z[g]);labels=labels[labels]
  if np.array_equal(z,labels):break
 assert np.array_equal(labels,labels[g]);idx=np.stack([i,j],axis=1)
 for name,b in [('id',v),('component',labels)]:
  u=b[t[idx]];high=u[:,:,1:16].reshape(len(i),-1);low=u[:,:,16:].reshape(len(i),-1);match=high[:,:,None]==low[:,None,:]
  masks=keep[idx].copy();masks[:,:,1:16]&=~match.any(2).reshape(len(i),2,-1);masks[:,:,16:]&=~match.any(1).reshape(len(i),2,-1)
  def diff(sl):
   w=masks[:,:,sl];count=w.sum(2);avg=(a[:,idx,sl]*w).sum(3)/np.maximum(count,1);return avg[:,:,0]-avg[:,:,1],count.min(1)>0
  head,hv=diff(slice(1,16));tail,tv=diff(slice(16,32));valid=hv&tv
  g1=(head[::-1]*np.sign(tail)).mean(0)*valid;c=head.mean(0)*np.sign(r[j].astype(float)-r[i])*valid
  for test,x in [('tail',g1),('name',c),('delta',g1-c)]:
   num=np.bincount(group,h*x,minlength=n);nb=num[ix].sum(1);ci=np.percentile(nb[db>0]/db[db>0],[2.5,97.5]);row=[k+1,name,test,len(i),np.average(valid,weights=h),num.sum()/den.sum(),*ci,int((num>0).sum())];rows.append(row);print(*row[:3],np.round(row[3:],3))
with Path('disjoint844.csv').open('w',newline='')as f:csv.writer(f).writerows(rows)
