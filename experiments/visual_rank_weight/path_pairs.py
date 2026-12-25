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

MODES=('CLIP', 'FP', 'NP', 'Qdir', 'Qscale', 'Pfix', 'Qfix', 'Pdir', 'Pscale', 'Qlog', 'Plog', 'Qatt', 'Patt')

def measure(raw,rel,idx):
 import torch
 assert rel[idx] and raw.shape==(13,17100)
 a=torch.from_numpy(raw);order=((a+1.)*.5).clamp(torch.finfo(a.dtype).eps,1.).topk(len(rel),sorted=True).indices.numpy()
 rank=order.argsort(axis=1)[:,rel]+1
 n=rank-(rank.argsort(axis=1).argsort(axis=1)+1)
 r=rank[[2,3,4,11,7,8,12]].mean(0);out=[]
 for ix in ([2,3,4,11],[2,7,8,12]):
  def diff(x):return x[ix[1]]+x[ix[2]]-x[ix[3]]-x[ix[0]]
  k=diff(n)/r;u=diff(n)/rank[ix].mean(0);total=diff(n/rank)
  out.append(np.stack([total,k,total-k,u,total-u,k*(rank[2]>1000),diff(n),np.ones_like(k)]).mean(1))
 return np.stack(out)
