"""Use CLIP's actual frozen suffix to decode penultimate local CLS states."""
import math
import torch
from torch.nn.functional import linear,normalize,max_pool2d


class PenultimateLocal:
    def __init__(self,model):
        self.model=model;self.visual=model.visual
        self.penultimate=self.visual.transformer.resblocks[-2]
        self.last=self.visual.transformer.resblocks[-1]
        self.handles=[self.penultimate.register_forward_pre_hook(self.capture_penultimate),self.last.register_forward_pre_hook(self.capture_last)]

    def capture_penultimate(self,module,args):self.early=args[0].detach()
    def capture_last(self,module,args):self.late=args[0].detach()

    def project(self,x):return normalize((self.visual.ln_post(x)@self.visual.proj).float(),dim=-1)

    def condition(self,block,incoming):
        x=block.ln_1(incoming);length,batch,width=x.shape;a=block.attn;heads=a.num_heads;dim=width//heads
        def reshape(z):return z.permute(1,0,2).reshape(batch,length,heads,dim).permute(0,2,1,3)
        q,k,v=map(reshape,linear(x,a.in_proj_weight,a.in_proj_bias).chunk(3,-1))
        logits=(q[:,:,:1]@k.transpose(-1,-2)/math.sqrt(dim)).squeeze(2);probability=logits.softmax(-1)
        local_value=probability[:,:,:1,None]*v[:,:,:1]+(1-probability[:,:,:1,None])*v[:,:,1:]
        conditional_prior=logits[:,:,1:].softmax(-1)
        native_value=(probability[:,:,:,None]*v).sum(2)
        identity=float(((conditional_prior[:,:,:,None]*local_value).sum(2)-native_value).abs().max())
        assert identity<1e-4,identity
        attention=linear(local_value.permute(0,2,1,3).reshape(batch,length-1,width),a.out_proj.weight,a.out_proj.bias)
        cls=incoming[0][:,None]+attention
        cls=cls+block.mlp(block.ln_2(cls))
        return cls,probability[:,:,1:].mean(1),identity,probability[:,:,0]

    def decode_last(self,patches,donors):
        # Each donor is an independent CLS, with its own self key/value.
        # Last-layer patch outputs cannot affect the final CLS readout.
        b=self.last;a=b.attn;batch,count,width=donors.shape;heads=a.num_heads;dim=width//heads
        _,pk,pv=linear(b.ln_1(patches),a.in_proj_weight,a.in_proj_bias).chunk(3,-1)
        q,k,v=linear(b.ln_1(donors),a.in_proj_weight,a.in_proj_bias).chunk(3,-1)
        def reshape(z):return z.reshape(batch,-1,heads,dim).permute(0,2,1,3)
        q,k,v,pk,pv=map(reshape,(q,k,v,pk,pv))
        scores=torch.cat([(q*k).sum(-1,keepdim=True),q@pk.transpose(-1,-2)],-1)/math.sqrt(dim)
        p=scores.softmax(-1)
        values=p[:,:,:,:1]*v+p[:,:,:,1:]@pv
        attention=linear(values.permute(0,2,1,3).reshape(batch,count,width),a.out_proj.weight,a.out_proj.bias)
        x=donors+attention;x=x+b.mlp(b.ln_2(x))
        return self.project(x)

    @torch.inference_mode()
    def __call__(self,pixels,verify=False):
        native=normalize(self.model.encode_image(pixels).float(),dim=-1)
        early=self.early;late=self.late
        early_cls,early_prior,early_identity,early_self=self.condition(self.penultimate,early)
        late_cls,late_prior,late_identity,late_self=self.condition(self.last,late)
        patches=late[1:].permute(1,0,2)
        donors=torch.cat([late[0][:,None],early_cls],1)
        decoded=self.decode_last(patches,donors)
        replay_error=float((decoded[:,0]-native).abs().max());assert replay_error<2e-6,replay_error
        explicit_error=0.
        if verify:
            states=late[:,0:2].repeat_interleave(2,1).clone()
            states[0]=early_cls[:2,:2].reshape(4,-1)
            explicit=self.project(self.last(states)[0]).reshape(2,2,-1)
            explicit_error=float((explicit-decoded[:2,1:3]).abs().max());assert explicit_error<2e-6,explicit_error
        mean=pixels.new_tensor([.48145466,.4578275,.40821073])[None,:,None,None]
        std=pixels.new_tensor([.26862954,.26130258,.27577711])[None,:,None,None]
        ink=(1-(pixels*std+mean).clamp(0,1)).amax(1,keepdim=True)
        occupied=max_pool2d(ink,32,stride=32).flatten(1)>(1/255+1e-6);occupied[~occupied.any(-1)]=True
        return dict(native=native,features={'penultimate_direct':self.project(early_cls),'penultimate_decoded':decoded[:,1:],'final_local':self.project(late_cls)},
            priors={'penultimate_direct':early_prior,'penultimate_decoded':early_prior,'final_local':late_prior},occupied=occupied,
            checks=dict(native_decoder_error=replay_error,explicit_decoder_error=explicit_error,early_expectation_error=early_identity,late_expectation_error=late_identity),
            self_mass=torch.stack([early_self,late_self],1))

    def close(self):
        for h in self.handles:h.remove()
