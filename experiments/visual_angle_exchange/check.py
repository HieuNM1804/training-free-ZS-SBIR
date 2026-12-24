import torch as t,tarfile,paths
from test_account import *
from diagnostics import PAIRS,MODES as m
assert m==MODES and len(set(PAIRS))==49
for n in (7,211,1103):
 x=rng.normal(size=(16,n)).round(1);rel=rng.random(n)<.15;rel[0:2]=True,False
 order=(-x).argsort(1,kind='stable');r=order.argsort(1)+1;out=account(x,rel,order);q=order[1];a=q[rel[q]];b=q[~rel[q]];expect=np.zeros((3,16,6))
 for u in a:
  k=(r[1,b]<r[1,u]).sum();l=min(k,len(b)-k);rank=r[1,u];d=int(rank>200)+int(rank>1000)
  f=(r[:,b[k-l:k]]>r[:,u,None]).sum(1);h=(r[:,b[k:k+l]]<r[:,u,None]).sum(1);c=np.stack([f*0+l,f,h],1)
  expect[d,:,:3]+=c;expect[d,:,3:]+=c/(rank*len(a))
 np.testing.assert_allclose(out[3:,:,:6],expect,atol=1.e-11)
 np.testing.assert_allclose(out[3:,:,10].sum(0),out[0,1,14]-out[0,:,14],atol=1.e-11)
print('direct checks passed')
t.manual_seed(42)
with tarfile.open('ket-qua/anh-anh/P119/visual.tgz') as z:
 ns={};exec(z.extractfile('image/experiments/one_sketch/visual.py').read(),ns)
 v=ns['VisionTransformer'](224,32,768,12,12,512).eval().requires_grad_(False)
 old={};exec(z.extractfile('image/experiments/one_sketch/paths.py').read(),old)
 u=t.randn(2,3,224,224);perm=t.randperm(49);y=paths.encode(v,u,perm);one=paths.encode(v,u[:1],perm)
 t.testing.assert_close(one,y[:1],rtol=1e-4,atol=2e-6)
 t.testing.assert_close(y[:,:6],old['encode'](v,u,perm)[:,:6],atol=0,rtol=0)
 assert paths.compare(y,one[0]).shape==(16,2) and t.isfinite(y).all()
 print('controls, isolation, angle pass',y.shape)
