"""Independent direct orthogonal projections of small AP cost tensors."""
import ast
from pathlib import Path
import torch
import numpy as np

p=Path(__file__).with_name('role_anova.py')
mod=ast.parse(p.read_text(encoding='utf8'))
mod.body=[n for n in mod.body if isinstance(n,ast.FunctionDef) and n.name in ('energy','decompose')]
ns={'torch':torch};exec(compile(mod,str(p),'exec'),ns)
gen=np.random.default_rng(42);torch.set_num_threads(1)
for k in range(180):
    q=gen.integers(2,17);m=gen.integers(1,12);n=gen.integers(1,21)
    rank=np.stack([gen.permutation(m+n)+1 for _ in range(q)])
    src=gen.integers(0,max(1,q//2),size=q)
    ok=np.arange(m+n)<m;gen.shuffle(ok)
    rp=rank[:,ok];rn=rank[:,~ok]
    h=(rn[:,None,:]<rp[:,:,None])/np.sqrt(rp[:,:,None]);Y=h.mean(0)
    S=np.stack([h[src==i].mean(0) for i in src])
    vals=np.zeros((3,2,2))
    for i,X in enumerate([np.broadcast_to(Y,h.shape),S-Y,h-S]):
        for j,U in enumerate([X.mean(1,keepdims=True),X-X.mean(1,keepdims=True)]):
            for l,V in enumerate([U.mean(2,keepdims=True),U-U.mean(2,keepdims=True)]):
                vals[i,j,l]=np.square(np.broadcast_to(V,h.shape)).sum()/m
    actual=ns['decompose'](torch.tensor(rank,dtype=torch.short),torch.tensor(src),torch.tensor(ok)).numpy()
    np.testing.assert_allclose(actual,vals,atol=1e-12,rtol=0)
    loss=q-(np.arange(1,m+1)/np.sort(rp,axis=1)).sum()/m
    np.testing.assert_allclose(actual.sum(),loss,atol=1e-12,rtol=0)
print('180 AP tensors and 2160 projection terms OK')
