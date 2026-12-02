"""Local patch substitutions with calibrated, native CLS self mass."""
import math
import torch
from torch.nn.functional import linear,normalize,max_pool2d


class LocalCLS:
    def __init__(self,model):
        self.model=model;self.block=model.visual.transformer.resblocks[-1]
        self.handle=self.block.register_forward_pre_hook(self.capture)

    def capture(self,module,args):self.incoming=args[0].detach()

    @torch.inference_mode()
    def __call__(self,pixels):
        native=normalize(self.model.encode_image(pixels).float(),dim=-1)
        visual=self.model.visual;block=self.block;incoming=self.incoming
        x=block.ln_1(incoming);length,batch,width=x.shape;attn=block.attn;heads=attn.num_heads;dim=width//heads
        def reshape(v):return v.permute(1,0,2).reshape(batch,length,heads,dim).permute(0,2,1,3)
        q,k,v=map(reshape,linear(x,attn.in_proj_weight,attn.in_proj_bias).chunk(3,-1))
        logits=(q[:,:,:1]@k.transpose(-1,-2)/math.sqrt(dim)).squeeze(2);a=logits.softmax(-1)
        native_values=(a[:,:,:,None]*v).sum(2)
        native_attention=linear(native_values.reshape(batch,width),attn.out_proj.weight,attn.out_proj.bias)
        def finish(attention):
            cls=incoming[0]
            if attention.ndim==3:cls=cls[:,None]
            h=cls+attention;h=h+block.mlp(block.ln_2(h))
            return normalize((visual.ln_post(h)@visual.proj).float(),dim=-1)
        error=float((finish(native_attention)-native).abs().max());assert error<2e-6,error
        pair=torch.stack([logits[:,:,:1].expand(-1,-1,length-1),logits[:,:,1:]],-1).softmax(-1)
        local_value=a[:,:,:1,None]*v[:,:,:1]+(1-a[:,:,:1,None])*v[:,:,1:]
        beta=logits[:,:,1:].softmax(-1)
        identity_error=float(((beta[:,:,:,None]*local_value).sum(2)-native_values).abs().max());assert identity_error<1e-4,identity_error
        local_attention=linear(local_value.permute(0,2,1,3).reshape(batch,length-1,width),attn.out_proj.weight,attn.out_proj.bias)
        local=finish(local_attention)
        mean=pixels.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None];std=pixels.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
        ink=(1-(pixels*std+mean).clamp(0,1)).amax(1,keepdim=True)
        occupied=max_pool2d(ink,32,stride=32).flatten(1)>(1/255+1e-6);occupied[~occupied.any(-1)]=True
        conditional_self=(pair[:,:,:,0]*occupied[:,None]).sum(-1)/occupied.sum(-1,keepdim=True)
        return dict(native=native,local=local,occupied=occupied,control_error=error,identity_error=identity_error,
                    native_self=a[:,:,0],conditional_self=conditional_self,patch_prior=a[:,:,1:].mean(1))

    def close(self):self.handle.remove()
