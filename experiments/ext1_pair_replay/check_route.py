"""CPU checks for the readout and the counterfactual measurements, never model training."""
import numpy as np
import torch
from torch.nn import functional as F
from types import SimpleNamespace
from . import route_transfer as rt,route_reversal as rr

@torch.inference_mode()
def check():
    torch.set_num_threads(1);rng=torch.Generator().manual_seed(42)
    def r(*s):return torch.randn(*s,generator=rng,dtype=torch.double)
    op={'out':r(768,768)/30,'gain':r(768),'proj':r(768,512)/30}
    att=SimpleNamespace(in_proj_weight=r(2304,768)/30,in_proj_bias=r(2304))
    block=SimpleNamespace(attn=att,ln_1=lambda z:F.layer_norm(z,(768,)))
    seq=r(50,3,768);bank=r(12,768)/30
    x,err=rt.read(block,seq,op,bank)
    assert err<1e-10 and x.shape==(3,5,512)
    idx=torch.cat([torch.tensor([0]),1+torch.randperm(49,generator=rng)])
    xp,_=rt.read(block,seq[idx],op,bank)
    xs=torch.cat([rt.read(block,row,op,bank)[0] for row in seq.split(1,dim=1)])
    for v in [xp,xs]:torch.testing.assert_close(v,x,rtol=0,atol=1.e-12)
    # Manually compute one head-aggregated vector for each choice of positional weights.
    for b in range(3):
        z=block.ln_1(seq[:,b])
        q,k,v=F.linear(z,att.in_proj_weight,att.in_proj_bias).chunk(3,dim=-1)
        V=v[1:]-att.in_proj_bias[-768:]
        U=[];N=[];P=[]
        for j in range(12):
            h=slice(64*j,64*j+64)
            N.append(((k[1:,h]@q[0,h])/8).softmax(0)@V[:,h])
            P.append((z[1:]@bank[j]).softmax(0)@V[:,h])
            U.append(V[:,h].mean(0))
        u,n,f=[torch.cat(a) for a in [U,N,P]]
        m=torch.stack([u,n,f,n-u,f-u])@op['out'].T
        y=F.normalize(((m-m.mean(-1,keepdim=True))*op['gain'])@op['proj'])
        torch.testing.assert_close(y,x[b],rtol=0,atol=1e-12)
    # Test both directions with unequal redraw counts, including photos not used as a source.
    g=torch.arange(25).repeat_interleave(5)
    s=torch.cat([torch.arange(0,125,5),torch.arange(0,125,5),torch.arange(1,125,5)])
    y=g[s];ix=torch.arange(len(g))
    for a,label,src,m,own in [(r(len(g),512),g,ix,y,s),(r(len(s),512),y,s,g,ix)]:
        res=rt.targets(a,label,src,m,own)
        direct=torch.stack([a[(label==c)&(src!=i)].mean(0)-a[label!=c].mean(0) for c,i in zip(m,own)])
        torch.testing.assert_close(res,direct,rtol=0,atol=1.e-12)
    gen=np.random.default_rng(42)
    code=gen.integers(0,13,300);h=gen.random(300);flip=gen.random(300)>.5
    best=rr.match(code,h,flip)
    for j in range(len(h)):
        pool=np.where((code==code[j])&~flip)[0]
        ans=pool[abs(h[pool]-h[j]).argmin()] if flip[j] and len(pool) else -1
        assert best[j]==ans
    Q=r(len(s),9).softmax(1);G=r(len(g),9).softmax(1)
    ids=np.stack([(Q+0.1*k).topk(2,dim=1).indices.numpy() for k in range(4)],1)
    ap=rr.query_ap(Q,G,g,s,ids)
    for j in range(len(s)):
        a,b=ids[j,3]
        for k in range(8):
            obs=Q[j].clone()
            if k==1:obs[[a,b]]=obs[[a,b]].mean()
            if k==2:obs[[a,b]]=obs[[b,a]]
            if k==3:obs[b]=0.
            if k>=4:obs[ids[j,k-4,0]]=0.
            ranks=(g[(G@obs).argsort(descending=True)]==y[j]).nonzero().flatten()+1
            np.testing.assert_allclose(ap[j,k],(np.arange(1,len(ranks)+1)/ranks.numpy()).mean(),atol=1e-12,rtol=0)
    print('All five readouts, permutation, individual encoding, 200 source exclusions, 300 matches, 600 AP tests OK')

if __name__=='__main__':check()
