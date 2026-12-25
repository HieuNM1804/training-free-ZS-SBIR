import numpy as np
from path_pairs import measure
import torch as t
for seed in range(14):
 r=np.random.default_rng(seed);x=r.uniform(-1,1,(22,38)).astype('f');rel=np.arange(38)%4==0
 if seed%3==0:x=x.round(1)
 if seed==0:x[:]=rel-.5
 if seed==1:x[:]=0
 z=measure(x,rel,0);v=((t.tensor(x)+1)/2).topk(len(rel)).indices.numpy()[4];ii=np.where(rel[v])[0];ref=sum((1.-(k+1)/(i+1))for k,i in enumerate(ii))/len(ii)
 np.testing.assert_allclose(z[:,:,:2].sum((1,2)),ref,atol=1e-9)
 if seed==1:assert np.all(z[:,:,0]==0)
print('14 synthetic checks passed')
