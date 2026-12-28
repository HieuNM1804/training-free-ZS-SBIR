import numpy as np
from bridge84 import unit,heads
from controlled84 import fixture
rng=np.random.default_rng(42)
for joint in [False,True]:
 v,p,t=fixture(joint,32875)
 target=np.ones((5,3));target[4,1:]=-1
 if not joint:target[2,1:]=-1
 for sd in [1e-5,1e-4,1e-3]:
  kept=0
  for _ in range(40):
   a,b,c=[unit(x+rng.normal(size=x.shape)*sd).astype('f') for x in [v,p,t]]
   s=heads(a,b,c);s[1]/=400;s[2:4]/=20
   assert np.abs(s).max()<=1
   y=(s+1)*.5
   kept+=int(np.array_equal(np.sign(y[:,:,0]-y[:,:,1]),target))
  print('joint' if joint else 'sketch',sd,kept,'/ 40')
