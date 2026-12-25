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

MODES=('CLIP', 'FP', 'NP', 'Qdir', 'Qscale', 'Pfix', 'Qfix', 'Pdir', 'Pscale', 'Qunit', 'Punit', 'Qatt', 'Patt')

def measure(raw,rel,idx):
 import torch
 assert rel[idx] and raw.shape==(13,17100)
 a=torch.from_numpy(raw);order=((a+1.)*.5).clamp(torch.finfo(a.dtype).eps,1.).topk(len(rel),sorted=True).indices.numpy()
 rank=order.argsort(axis=1)[:,rel]+1
 n=rank-(rank.argsort(axis=1).argsort(axis=1)+1)
 r=rank[[2,3,4,11,7,8,12]].mean(0)
 out=[]
 for d,s,v,t in ((3,4,9,11),(7,8,10,12)):
  # Only count margins below zero and ties, after KD scoring. No alternative AP.
  x=raw[d].astype(np.float64)+raw[s]-raw[2]
  bad=np.sort(x[~rel]); good=x[rel]
  a=np.searchsorted(bad,good,'left');b=np.searchsorted(bad,good,'right')
  e=len(bad)-(a+b)*.5
  ca=(n[v]-n[t])/r;cb=(e-n[v])/r;ch=(n[d]+n[s]-n[2]-e)/r
  k=(n[d]+n[s]-n[t]-n[2])/r
  assert np.max(abs(ca+cb+ch-k))<1.e-10
  out.append(np.stack([ca,cb,ch,k,cb*(rank[2]<=1000),abs(cb),(b-a)/r,e-n[v]]).mean(1))
 return np.stack(out)
