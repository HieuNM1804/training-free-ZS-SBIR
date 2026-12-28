import torch as t
from paths import assignment
from pathlib import Path
import json,hashlib
t.set_num_threads(1);t.manual_seed(42);A=Path(__file__).resolve().parent
loc=t.arange(49);perm=t.rand(1,12,49).argsort(-1);n=0
for count in (1,2,5,17,33,49):
 for _ in range(10):
  labels=loc if count==49 else t.randint(count,(49,));seq=labels[None,:,None].expand(1,49,3)
  q=assignment(seq,perm);assert q.shape==(3,12,49)
  assert (q.sort(-1).values==loc).all() and (labels[q[1]]==labels).all()
  single=(labels[:,None]==labels).sum(-1)==1
  assert (q[1,:,single]==loc[single]).all() and (q[2,:,~single]==loc[~single]).all()
  assert (q[0]==perm.argsort(-1)).all();g=t.rand(3,12,49,1)
  assert t.equal(g.sort(2).values,g.gather(2,q[...,None]).sort(2).values);n+=1
print('synthetic permutation cases',n)
