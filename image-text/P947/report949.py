import numpy as np,csv
from collections import defaultdict
rows=[['ext','donor','n','weighted_coverage','transfer','own','lo_gain_own','hi_gain_own','nclass']]
for k in (0,1):
 a=np.load(f'p948{k}.npz');g=np.load(f'../P940/p940b{k}.npz');r=np.load(f'../P376/{k}.npz');e=np.load(f'../P945/p946{k}.npz');ix=a['idx'];y=a['y'];w=a['W'].reshape(-1,16,2).astype(int);C=len(set(y));src=e['sources'];assert all(np.array_equal(ix,v['idx'])for v in (e,g));sel=np.random.default_rng(42).integers(C,size=(10000,C))
 G=g['own'][:,0].astype(float).reshape(w.shape);A=a['A'].astype(float)*100;D=(A[:,:,1:17]-A[:,:,17:]).transpose(0,2,1)*np.sign(w[:,:,1]-w[:,:,0])[:,:,None];f=(abs(G[:,:,0]-G[:,:,1])*90<=.1)&(w!=r['w'][ix,None,None]).all(-1);q,j=np.where(f);d=D[q,j];hits=defaultdict(list)
 for n,p in enumerate(np.sort(w[q,j],axis=1)):hits[tuple(p)].append(n)
 out={}
 for kind in ['same','foreign']:
  m=np.zeros(len(q),bool);v=np.zeros_like(d)
  for ns in hits.values():
   if len(ns)<2:continue
   for n in ns:
    js=[t for t in ns if src[q[t]]!=src[q[n]] and (y[q[t]]==y[q[n]])==(kind=='same')]
    if js:m[n]=True;v[n]=np.sign(d[js,::-1]).mean(0)
  B=lambda t:np.bincount(y[q],(m[:,None]*t).sum(1),minlength=C)
  mass=B(abs(d));den=mass.sum();own=B(d*np.sign(d[:,::-1]));other=B(d*v);ci=np.nanpercentile(50*(own-other)[sel].sum(1)/mass[sel].sum(1),[2.5,97.5]);row=[k+1,kind,m.sum(),100*den/abs(d).sum(),50+50*other.sum()/den,50+50*own.sum()/den,*ci,(mass>0).sum()];print(row);rows.append(row);out[kind]=v;out[kind+'mask']=m
 np.savez_compressed(f'p949{k}.npz',q=q,j=j,d=d,idx=ix,y=y,**out)
with open('effects949.csv','w',newline='')as fp:csv.writer(fp).writerows(rows)
