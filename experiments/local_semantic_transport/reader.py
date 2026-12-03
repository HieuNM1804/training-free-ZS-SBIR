import torch
from torch.nn.functional import linear,normalize

class Reader:
    def __init__(self,model):
        self.model=model;self.visual=model.visual;self.state=None
        def capture(module,args):self.state=args[0].detach().clone()
        self.handle=self.visual.transformer.resblocks[-1].register_forward_pre_hook(capture)
    def close(self):self.handle.remove()
    @torch.inference_mode()
    def __call__(self,pixels):
        native=normalize(self.model.encode_image(pixels),dim=-1);x=self.state
        block=self.visual.transformer.resblocks[-1];n=len(pixels)
        z=linear(block.ln_1(x),block.attn.in_proj_weight,block.attn.in_proj_bias)
        q,k,v=z.reshape(50,n,3,12,64).permute(2,1,3,0,4).unbind(0)
        alpha=(torch.einsum('bhd,bhjd->bhj',q[:,:,0],k)/8).softmax(-1)
        mass=alpha[:,:,:1,None]
        responses=mass*v[:,:,:1]+(1-mass)*v[:,:,1:]
        responses=responses.permute(0,2,1,3).reshape(n,49,768)
        hidden=x[0][:,None]+linear(responses,block.attn.out_proj.weight,block.attn.out_proj.bias)
        hidden=hidden+block.mlp(block.ln_2(hidden))
        local=normalize(self.visual.ln_post(hidden)@self.visual.proj,dim=-1)
        marginal=alpha[:,:,1:].double().mean(1)
        marginal=marginal/marginal.sum(-1,keepdim=True)
        return native,local,marginal
