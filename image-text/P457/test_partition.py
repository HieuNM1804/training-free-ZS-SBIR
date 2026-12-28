import torch as t, math
from paths import repartition
t.set_num_threads(1);t.manual_seed(42)
for sd in (0.,.01,1.,4.,30.):
 for rep in range(8):
  l=t.randn(5,12,50,50,dtype=t.float64)*sd
  if rep%2==1:l[:,:,:,2:20]=l[:,:,:,1:2].clone()
  g=l.softmax(-1)[:,:,1:,:1];new,err=repartition(l,g)
  assert err[0]==0 and err[1]<1e-10 and t.isfinite(new).all()
  A=l[1,:,1:,:1]-l[1,:,1:,1:].mean(-1,keepdim=True)
  assert (A*(new[1]-g[1])).sum(1).min()>-1e-10
  a,e=repartition(l+t.randn_like(l[...,:1]),g)
  assert (a-new).abs().max()<1e-9
print('40 partition tests passed')
