"""Evaluator only, after scores are final. Never staged in the retrieval worker."""
from pathlib import Path
import re
import numpy as np

def links(photos,queries):
    table={(p.parent.name,p.stem):i for i,p in enumerate(photos)}
    assert len(photos)==len(table)==17100
    src=[table[(p.parent.name,re.sub(r'-[0-9]+$','',p.stem))] for p in queries]
    assert len(src)==14179 and len(set(src))==2500
    return src

MODES=('CLIP', 'FP', 'Qproj', 'P01', 'Psham', 'Drop', 'Photo', 'Parallel', 'Rotate', 'Angle', 'Both', 'B10', 'VP', 'VQ', 'VV', 'Support', 'EarlyParallel', 'LateStart', 'A11', 'Sketch', 'OldV', 'NP')

def measure(raw,rel,idx):
 import torch
 assert rel[idx];s=((torch.from_numpy(raw.copy())+1)*.5).clamp(torch.finfo(torch.float32).eps,1.)
 o=s[4].topk(len(rel),sorted=True).indices.numpy();k=s.numpy();r=np.flatnonzero(rel[o])+1
 R=len(r);n=r-np.arange(1,R+1);L=np.minimum(n,16)
 i=np.repeat(np.arange(R),L);l=L[i];j=np.arange(len(i))-(L.cumsum()-L)[i];a=n[i]*j//l;b=n[i]*(j+1)//l
 pos=o[r[i]-1];w=(b-a)/(R*r[i]);assert abs(w.sum()-(n/r).mean())<1.e-9
 band=(r[i]>200).astype(int)+(r[i]>1000);z=np.zeros((2,3,20),float)
 for t in range(2):
  rng=np.random.default_rng([42+t,idx]);neg=o[~rel[o]][rng.integers(a,b)]
  d=k[:,pos]-k[:,neg];assert (d[4]<=0).all()
  good=d>0;bad=d<0;old=bad[0]&bad[4];same=bad[1]&bad[4];u=pos!=idx
  P=good[[3,5,6,7,8,9,20]].any(0);Q=good[[2,19]].any(0)
  others=np.flatnonzero(rel);widx=np.searchsorted(others,pos);rnd=rng.integers(R-1,size=len(i));ctrl=others[rnd+(rnd>=widx)]
  group=[bad[4],~bad[4],old,old&bad[11]&bad[18]&bad[1],good[0]&bad[4],same,P&same,Q&same,u,u&(k[4,idx]>k[4,neg]),u&(k[4,ctrl]>k[4,neg]),bad[4]&bad[11]&bad[18],bad[4]&good[1],good[11]&bad[4],good[18]&bad[4],bad[4]&bad[3],bad[4]&good[21],raw[4,pos]-raw[4,neg],raw[0,pos]-raw[0,neg],raw[4,idx]-raw[4,neg]]
  for c,h in enumerate(group):z[t,:,c]=np.bincount(band,weights=w*h,minlength=3)
 return z
