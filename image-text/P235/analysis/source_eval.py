import os,sys,numpy as np
from pathlib import Path
from experiments.one_sketch.evaluate import data,ext1_paths
names=sorted(data.UNSEEN_CLASSES['sketchy_1']);photos,qs=ext1_paths(names,True)
from collections import defaultdict
ind=defaultdict(list)
for i,p in enumerate(photos):ind[p.parent.name,p.stem].append(i)
ix=[ind.get((q.parent.name,q.stem.rsplit('-',1)[0]),[]) for q in qs]
print(len(photos),len(qs),sum(len(l)==1 for l in ix),sum(len(l)>1 for l in ix),len({j for L in ix for j in L}))
print([(p.parent.name,p.name) for p in photos[:3]],[(p.parent.name,p.name) for p in qs[:3]])
if all(len(l)==1 for l in ix):np.save('match.npy',np.array(ix,dtype=np.uint16)[:,0])
