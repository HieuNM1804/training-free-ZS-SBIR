"""Exact native CLS output with shared patch projections."""
import torch
from torch.nn.functional import linear,normalize

class Reader:
    def __init__(self,visual,bank):
        self.v=visual;self.b=visual.transformer.resblocks[-1];self.bank=bank
        y=bank@torch.linalg.pinv(visual.proj.double()).float()
        z=(y-visual.ln_post.bias)/visual.ln_post.weight
        self.directions=(z-z.mean(-1,keepdim=True))/z.std(-1,keepdim=True,unbiased=False)
        self.perm=torch.randperm(len(bank),generator=torch.Generator().manual_seed(42)).cuda()

    def donors(self,cls):
        return self.directions[None]*cls.std(-1,keepdim=True,unbiased=False)[:,None]+cls.mean(-1,keepdim=True)[:,None]

    def read(self,tokens,donors):
        # tokens B,L,D; donors B,C,D. Every candidate has its own CLS key/value.
        b=self.b;a=b.attn;B,C,D=donors.shape;H=a.num_heads;d=D//H
        p=linear(b.ln_1(tokens[:,1:]),a.in_proj_weight,a.in_proj_bias)
        _,pk,pv=p.chunk(3,-1);q,k,v=linear(b.ln_1(donors),a.in_proj_weight,a.in_proj_bias).chunk(3,-1)
        def patch(z):return z.reshape(B,-1,H,d).permute(0,2,1,3)
        def concept(z):return z.reshape(B,C,H,d).permute(0,2,1,3)
        q,k,v=map(concept,(q,k,v));pk,pv=map(patch,(pk,pv))
        scores=torch.cat(((q*k).sum(-1,keepdim=True),q@pk.transpose(-1,-2)),-1)/d**.5
        weights=scores.softmax(-1)
        pooled=weights[:,:,:,:1]*v+weights[:,:,:,1:]@pv
        att=linear(pooled.permute(0,2,1,3).reshape(B,C,D),a.out_proj.weight,a.out_proj.bias)
        x=donors+att;x=x+b.mlp(b.ln_2(x))
        return normalize(self.v.ln_post(x)@self.v.proj,dim=-1)

    def evidence(self,tokens,blank):
        donors=self.donors(tokens[:,0]);actual=self.read(tokens,donors)
        reference=self.read(blank.expand(len(tokens),-1,-1),donors)
        delta=actual-reference
        primary=(delta*self.bank[None]).sum(-1)
        permuted=(delta[:,self.perm]*self.bank[None]).sum(-1)
        return primary,permuted
