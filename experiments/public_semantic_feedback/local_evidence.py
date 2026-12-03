import math,torch
from torch.nn.functional import linear,normalize

@torch.inference_mode()
def kernel(visual,states,source):
    block=visual.transformer.resblocks[-1];a=block.attn
    length,batch,width=states.shape;heads=a.num_heads;dim=width//heads
    def shape(t):return t.permute(1,0,2).reshape(batch,length,heads,dim).permute(0,2,1,3)
    q,k,v=map(shape,linear(block.ln_1(states),a.in_proj_weight,a.in_proj_bias).chunk(3,-1))
    alpha=(q[:,:,:1]@k.transpose(-1,-2)/math.sqrt(dim)).squeeze(-2).softmax(-1)
    self_mass=alpha[:,:,:1]
    pooled=(self_mass[:,:,:,None]*v[:,:,:1]+(1-self_mass[:,:,:,None])*v[:,:,1:])
    pooled=pooled.permute(0,2,1,3).reshape(batch,49,width)
    hidden=states[0][:,None]+linear(pooled,a.out_proj.weight,a.out_proj.bias)
    hidden=hidden+block.mlp(block.ln_2(hidden))
    local=normalize(visual.ln_post(hidden)@visual.proj,dim=-1)
    log_probability=(100*(local.double()@source.double().T)).log_softmax(-1)
    probability=log_probability.exp()
    kl=(probability*log_probability).sum(-1,keepdim=True)-probability@log_probability.transpose(-1,-2)
    kl=kl.clamp_min(0)
    result=1/(1+kl)
    error=float((result.diagonal(dim1=-2,dim2=-1)-1).abs().max())
    assert torch.isfinite(result).all() and error<1e-10,error
    return result.float(),dict(kernel_diagonal=error),probability
