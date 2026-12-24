import torch as t, torch.nn.functional as F
import paths as p
import tarfile,math
from pathlib import Path
from diagnostics import MODES,PAIRS
from path_pairs import MODES as M
assert M==MODES and len(p.PAIRED)==len(M)==16 and len(set(PAIRS))==len(PAIRS)
t.manual_seed(42)
for dtype in [t.float64,t.float32]:
 for beta in [0.,.01,1.,10.]:
    x=t.randn(5,12,49,dtype=dtype)*beta+3
    v=t.randn(5,12,49,64,dtype=dtype)
    a,r=p.split_weights(x); l=x.double()-x.double().mean(-1,True)
    h=F.normalize(l,dim=-1); w=v.double()-h[...,None]*(h[...,None]*v.double()).sum(-2,True)
    expected=(a.double()[...,None]*w).sum(-2)
    got=((a-r)[...,None]*v).sum(-2).double()
    t.testing.assert_close(expected,got,rtol=1e-5,atol=2e-6)
    assert r.sum(-1).abs().max()<1e-6
    kl=((a.double()-1/49)*(x.double().log_softmax(-1)+math.log(49))).sum(-1)
    t.testing.assert_close(kl,(a*l).sum(-1),atol=5e-6,rtol=1e-5)
with tarfile.open('ket-qua/anh-anh/P116/visual.tgz') as z:
 ns={};exec(z.extractfile('image/experiments/one_sketch/visual.py').read(),ns)
 v=ns['VisionTransformer'](224,32,768,12,12,512).eval().requires_grad_(False)
 u=t.randn(2,3,224,224);perm=t.randperm(49)
 y=p.encode(v,u,perm);one=p.encode(v,u[:1],perm)
 t.testing.assert_close(one,y[:1],rtol=1e-4,atol=2e-6)
 t.testing.assert_close((y[:,1]*y[:,6]).sum(1),(y[:,1]*y[:,11]).sum(1))
 assert p.compare(y,one[0]).shape==(16,2) and t.isfinite(y).all()
 print('independent projection, KL, batch isolation, angle, synthetic encoder pass',y.shape)
