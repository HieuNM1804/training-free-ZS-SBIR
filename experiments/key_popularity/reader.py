import math
import torch
from torch.nn.functional import linear,normalize

class Reader:
    def __init__(self,model,source=None):
        self.model=model;self.visual=model.visual;self.state=None
        def hook(module,args):self.state=args[0].detach().clone()
        self.hook=self.visual.transformer.resblocks[-1].register_forward_pre_hook(hook)
        self.permutation=torch.randperm(49,generator=torch.Generator().manual_seed(137))

    def close(self):self.hook.remove()

    def decode(self,weights,v,x):
        block=self.visual.transformer.resblocks[-1]
        response=(weights.unsqueeze(-1)*v).sum(-2).reshape(len(v),768)
        cls=x[0]+linear(response,block.attn.out_proj.weight,block.attn.out_proj.bias)
        cls=cls+block.mlp(block.ln_2(cls))
        return normalize(self.visual.ln_post(cls)@self.visual.proj,dim=-1)

    @torch.inference_mode()
    def __call__(self,pixels,verify=False):
        native=normalize(self.model.encode_image(pixels),dim=-1);x=self.state
        block=self.visual.transformer.resblocks[-1];n=len(pixels)
        z=linear(block.ln_1(x),block.attn.in_proj_weight,block.attn.in_proj_bias)
        q,k,v=z.reshape(50,n,3,12,64).permute(2,1,3,0,4).unbind(0)
        logits=(q@k.transpose(-1,-2))/math.sqrt(64)
        original=logits[:,:,0].softmax(-1)
        logalpha=logits[:,:,0,1:].double().log_softmax(-1)
        logm=logits[:,:,1:,1:].double().log_softmax(-1).logsumexp(-2)-math.log(49)
        ratio=(logalpha-logm).softmax(-1)
        control=(logalpha-logm[:,:,self.permutation]).softmax(-1)
        def weights(p):
            return torch.cat([original[:,:,:1],(1-original[:,:,:1])*p.to(original.dtype)],-1)
        features=dict(native=native,marginal_ratio=self.decode(weights(ratio),v,x),
                      permuted_marginal_ratio=self.decode(weights(control),v,x))
        checks={}
        if verify:
            checks['native_reconstruction']=float((self.decode(original,v,x)-native).abs().max())
            checks['uniform_denominator']=float((self.decode(weights(logalpha.exp()),v,x)-native).abs().max())
            checks['mass']=float((weights(ratio).sum(-1)-1).abs().max())
            assert max(checks.values())<1e-5,checks
        observations=dict(native_conditional=logalpha.exp().float(),marginal=logm.exp().float(),
                          ratio=ratio.float(),permuted_ratio=control.float(),self_mass=original[:,:,0])
        return features,observations,checks
