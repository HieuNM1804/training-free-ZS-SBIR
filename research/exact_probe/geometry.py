"""Exact affine LayerNorm/projection preimages, without differentiation."""
import torch

class Preimage:
    def __init__(self,visual,bank):
        self.v=visual;self.bank=bank.double();self.D=visual.proj.shape[0]
        self.eps=visual.ln_post.eps
        G=visual.ln_post.weight.double()[:,None]*visual.proj.double()
        A=torch.cat((G,torch.ones(self.D,1,device=G.device,dtype=G.dtype)),1)
        inverse=torch.linalg.pinv(A)
        bias=visual.ln_post.bias.double()@visual.proj.double()
        zero=torch.zeros(1,device=G.device,dtype=G.dtype)
        self.a=torch.cat((-bias,zero))@inverse
        rhs=torch.cat((self.bank,torch.zeros(len(bank),1,device=G.device,dtype=G.dtype)),1)
        self.b=rhs@inverse;self.projector=A@inverse
        self.rank=int(torch.linalg.matrix_rank(A))

    def donors(self,cls):
        x=cls.double();mean=x.mean(-1,keepdim=True)
        sigma=x.std(-1,keepdim=True,unbiased=False)
        standardized=(x-mean)/sigma
        kappa=sigma/(sigma.square()+self.eps).sqrt()
        aa=self.a.square().sum();bb=self.b.square().sum(-1);ab=self.b@self.a
        discriminant=ab.square()-bb*(aa-self.D*kappa.square())
        assert discriminant.min()>0,discriminant.min()
        low=(-ab-discriminant.sqrt())/bb;high=(-ab+discriminant.sqrt())/bb
        assert high.min()>0,high.min()
        positive_low=low.clamp_min(0)
        unit=torch.ones_like(high)
        feasible=(unit>=positive_low)&(unit<=high)
        alpha=torch.where(feasible,unit,(positive_low+high)/2)
        minimum=(self.a[None,None]+alpha[:,:,None]*self.b[None])/kappa[:,:,None]
        remaining=self.D-minimum.square().sum(-1)
        assert remaining.min()>0,remaining.min()
        null=standardized-standardized@self.projector
        nullnorm=null.norm(dim=-1,keepdim=True);assert nullnorm.min()>1e-8
        z=minimum+remaining.sqrt()[:,:,None]*(null/nullnorm)[:,None]
        donor=mean[:,None]+sigma[:,None]*z
        return donor.float(),dict(alpha=alpha,min_remaining=remaining.min(),unit_output_fraction=feasible.float().mean(),standardized=z)
