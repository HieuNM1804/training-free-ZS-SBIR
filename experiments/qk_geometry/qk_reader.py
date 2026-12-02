"""Separate exact QK alignment from PEARL's finite polar contraction."""
import math
import torch
from torch.nn.functional import linear,normalize,max_pool2d


def polar_default(m):
    # Matches pinned PEARL pearl/attn.py: five steps, epsilon1e-6.
    identity=torch.eye(m.shape[-1],device=m.device,dtype=m.dtype).expand_as(m)
    a=m.transpose(-1,-2)@m
    norm=a.flatten(-2).norm(dim=-1).clamp_min(1e-6)[...,None,None]
    y=a/norm+1e-6*identity;z=identity.clone()
    for _ in range(5):
        t=.5*(3*identity-z@y);y=y@t;z=t@z
    return m@(z/norm.sqrt())


class QKGeometry:
    def __init__(self,model):
        self.model=model;self.block=model.visual.transformer.resblocks[-1]
        self.handle=self.block.register_forward_pre_hook(self.capture)

    def capture(self,module,args):self.incoming=args[0].detach()

    @torch.inference_mode()
    def __call__(self,pixels):
        native=normalize(self.model.encode_image(pixels).float(),dim=-1)
        visual=self.model.visual;block=self.block;incoming=self.incoming
        x=block.ln_1(incoming);length,batch,width=x.shape;a=block.attn;heads=a.num_heads;dim=width//heads
        def reshape(v):return v.permute(1,0,2).reshape(batch,length,heads,dim).permute(0,2,1,3)
        q,k,v=map(reshape,linear(x,a.in_proj_weight,a.in_proj_bias).chunk(3,-1))
        weights=q.norm(dim=-1,keepdim=True);weights[:,:,0]=0
        weights=weights/(weights.sum(-2,keepdim=True)+1e-6)
        qc=q-(weights*q).sum(-2,keepdim=True);kc=k-(weights*k).sum(-2,keepdim=True)
        m=kc.transpose(-1,-2)@qc
        polar=polar_default(m)
        u,s,vh=torch.linalg.svd(m.double(),full_matrices=False)
        exact=(u@vh).float()
        rotation_identity=torch.eye(dim,device=x.device)
        orth_p=(polar.transpose(-1,-2)@polar-rotation_identity).square().sum((-1,-2)).sqrt()
        orth_s=(exact.transpose(-1,-2)@exact-rotation_identity).square().sum((-1,-2)).sqrt()
        assert float(orth_s.max())<2e-5
        patterns={
            'native':(q[:,:,:1]@k.transpose(-1,-2)/math.sqrt(dim)).softmax(-1).squeeze(2),
            'polar5':(q[:,:,:1]@(k@polar).transpose(-1,-2)/math.sqrt(dim)).softmax(-1).squeeze(2),
            'exact_svd':(q[:,:,:1]@(k@exact).transpose(-1,-2)/math.sqrt(dim)).softmax(-1).squeeze(2),
            'uniform':torch.full((batch,heads,length),1/length,device=x.device),
        }
        def finish(probability):
            value=(probability[:,:,:,None]*v).sum(2).reshape(batch,width)
            h=incoming[0]+linear(value,a.out_proj.weight,a.out_proj.bias)
            h=h+block.mlp(block.ln_2(h))
            return normalize((visual.ln_post(h)@visual.proj).float(),dim=-1)
        outputs={name:finish(p) for name,p in patterns.items()}
        error=float((outputs['native']-native).abs().max());assert error<2e-6,error
        outputs['native']=native
        mean=pixels.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None]
        std=pixels.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
        ink=(1-(pixels*std+mean).clamp(0,1)).amax(1,keepdim=True)
        occupied=max_pool2d(ink,32,stride=32).flatten(1)>(1/255+1e-6)
        statistics={}
        for name,p in patterns.items():
            entropy=-(p*p.clamp_min(1e-30).log()).sum(-1)
            statistics[name]=torch.stack([p[:,:,0],(p[:,:,1:]*occupied[:,None]).sum(-1),entropy],-1)
        geometry=torch.stack([orth_p,orth_s,(polar.square().sum((-1,-2))/dim).sqrt(),
            ((kc@polar).norm(dim=-1)/kc.norm(dim=-1).clamp_min(1e-30)).mean(-1),
            (s>s[:,:,:1]*1e-6).sum(-1).float()],-1)
        return outputs,statistics,geometry,error

    def close(self):self.handle.remove()
