"""CPU tests for the spatial intervention. No dataset required."""
import torch
import numpy as np
from torch.nn import functional as F
from types import SimpleNamespace
from . import ordered_route as m

def brute(a,f):
    perm=np.argsort(-f,kind='stable')
    raw=a[perm];key=f[perm];n=len(a)
    losses=[];vals=[]
    for mask in range(1<<(n-1)):
        cuts=[j+1 for j in range(n-1) if mask>>j&1]
        if any(key[j-1]==key[j] for j in cuts):continue
        z=np.concatenate([np.full(len(v),v.mean()) for v in np.split(raw,cuts)])
        if np.any(np.diff(z)>1.e-13):continue
        losses.append(((raw-z)**2).sum());vals.append(z)
    return vals[np.argmin(losses)][np.argsort(perm)]

@torch.inference_mode()
def check():
    from baselines.text601_k8_sum.native_clip import ResidualAttentionBlock
    torch.set_num_threads(1);torch.manual_seed(42)
    for n in range(2,9):
        a=torch.rand(32,n,dtype=torch.double)
        f=torch.randn_like(a)
        f[16:]=f[16:].round();f[0]=0;f[1]=a[1]
        p=m.ordered_projection(a,f)
        true=np.stack([brute(v,u) for v,u in zip(a.numpy(),f.numpy())])
        np.testing.assert_allclose(p.numpy(),true,atol=1.e-12,rtol=0)
        assert m.projection_test(a,f,p).max()<1.e-10
    print('224 exhaustive order and tie problems OK',flush=True)
    a=torch.randn(12,12,50,dtype=torch.double).softmax(-1)[...,1:]
    f=torch.randn_like(a)
    p=m.ordered_projection(a,f)
    assert m.projection_test(a,f,p).max()<1.e-10
    i=torch.randperm(49)
    for z in [m.ordered_projection(p,f),m.ordered_projection(a,3*f+4),
              m.ordered_projection(a[...,i],f[...,i])[...,i.argsort()]]:
        torch.testing.assert_close(z,p,atol=1.e-12,rtol=0)
    torch.testing.assert_close(p.sum(-1),a.sum(-1),atol=1.e-12,rtol=0)
    assert (p.square().sum(-1)<=a.square().sum(-1)+1e-13).all()
    print('49 patch permutation, rescaling, idempotence and conservation OK',flush=True)
    last=ResidualAttentionBlock(768,12).eval().requires_grad_(False)
    v=SimpleNamespace(ln_post=torch.nn.LayerNorm(768).eval().requires_grad_(False),proj=torch.randn(768,512))
    z=torch.randn(50,5,768);filters=torch.randn(12,768)
    p,t,o=m.terms(last,z,filters)
    ref=F.normalize(v.ln_post(last(z)[0])@v.proj)
    torch.testing.assert_close(m.finish(v,last,z,p,t),ref,atol=1e-6,rtol=0)
    out=m.encode_last(v,last,z,filters)
    single=torch.cat([m.encode_last(v,last,u,filters) for u in z.split(1,1)])
    torch.testing.assert_close(out,single,atol=1e-6,rtol=0)
    print('Native block replay and single-image isolation OK')
if __name__=='__main__':check()
