from pathlib import Path
import torch as t, torch.nn.functional as F
import paths as p
import tarfile,sys
from diagnostics import PAIRS,MODES
from path_pairs import MODES as M
t.manual_seed(42)
assert M==MODES and len(M)==len(p.PAIRED)==16 and len(PAIRS)==len(set(PAIRS))==49 and (7,3) in PAIRS
x=t.randn(7,5,32,dtype=t.double);d=t.randn_like(x);w=t.randn(32,32,dtype=t.double)
for m in (lambda v:v@w+1,lambda v:F.gelu(F.layer_norm(v,(32,))@w)):
 y=m(x[:,None]+d[None]);row,col,avg=p.marginals(x,d,m)
 t.testing.assert_close(avg,y.mean((0,1))[None]);r=y-row[:,None]-col[None]+avg
 for i in [0,1]:t.testing.assert_close(r.mean(i),t.zeros_like(row))
 t.testing.assert_close(m(x+d),row+col-avg+r[range(7),range(7)])
 print('interaction norm',float(r.norm()))
with tarfile.open('ket-qua/anh-anh/P116b/visual.tgz') as z:
 ns={};exec(z.extractfile('image/experiments/one_sketch/visual.py').read(),ns)
 v=ns['VisionTransformer'](224,32,768,12,12,512).eval().requires_grad_(False)
 old={};exec(z.extractfile('image/experiments/one_sketch/paths.py').read(),old)
 u=t.randn(2,3,224,224);perm=t.randperm(49)
 y=p.encode(v,u,perm);one=p.encode(v,u[:1],perm)
 t.testing.assert_close(one,y[:1],rtol=1e-4,atol=2e-6)
 t.testing.assert_close(y[:,:5],old['encode'](v,u,perm)[:,:5],atol=0,rtol=0)
 t.testing.assert_close((y[:,1]*y[:,6]).sum(1),(y[:,1]*y[:,13]).sum(1))
 assert p.compare(y,one[0]).shape==(16,2) and t.isfinite(y).all()
 print('controls, interaction, isolation, angle pass',y.shape)
 print([l for l in z.extractfile('image/experiments/one_sketch/worker.py').read().decode().splitlines() if '14' in l or 'paths.' in l or 'shape' in l][:14])
