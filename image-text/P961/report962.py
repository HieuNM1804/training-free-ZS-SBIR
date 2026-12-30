from pathlib import Path as P
import numpy as np,csv
rows=[['ext','study','axis','test','arm','n','mean','lo','hi']]
for k in [0,1]:
 a=np.load(f'p961{k}.npz');y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));v=a['R'];W=a['O'].astype(float)
 for f,mat,names in [('961',W,'P376 CLIP N49F49 AB BA Aperm permA randomAB randomBA A B'.split())]+[(str(j),np.load(f'../P952/p{j}{k}.npz')['O'].astype(float)[:,:1],['map','shuffle','attn']) for j in (953,954)]:
  for idx in range(mat.shape[1]):
   u=v[:,idx,0]>=0;g=W[u,idx,:,[0,9,10][idx]];x=mat[u,idx];c,b,d=g.T;assert ((b>c)&(c>d)).all();w=(c-d)/(b-d);q,m,n=x.transpose(1,0,2);r=q-n-w[:,None]*(m-n);ord0=(np.sign(q-m)+np.sign(q-n))*.5;sgn=np.sign(r);sgn[abs(r)<1e-13]=0
   for t,H in [('raw',sgn),('ordinal',ord0)]:
    for name,h in zip(names,H.T):
     mass=np.bincount(y[u],minlength=C);score=np.bincount(y[u],50+50*h,minlength=C);row=[k+1,f,t,['P376','A','B'][idx],name,u.sum(),score.sum()/u.sum(),*np.percentile(score[sel].sum(1)/mass[sel].sum(1),[2.5,97.5])];rows.append(row)
     if idx==0 and name in ('P376','AB','BA','map','N49F49'):print(k+1,f,t,name,np.round(row[-3:],3))
     if f=='961'and name==row[3]:assert abs(row[6]-50)<1.e-8
with open('effects962.csv','w',newline='') as f:csv.writer(f).writerows(rows)
