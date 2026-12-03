"""Native residual snapshots and unchanged suffix decoding."""
import torch
from torch.nn.functional import normalize

class Reader:
    def __init__(self,model):
        self.model=model;self.visual=model.visual;self.current={}
        self.hooks=[self.visual.ln_pre.register_forward_hook(self.capture(0,True))]
        self.hooks += [block.register_forward_hook(self.capture(i+1,False)) for i,block in enumerate(self.visual.transformer.resblocks)]

    def capture(self,index,batch_first):
        def hook(module,args,output):
            value=output.permute(1,0,2) if batch_first else output
            if len(self.take):self.current[index]=value[:,self.take].detach().cpu().clone()
        return hook

    @torch.inference_mode()
    def extract(self,pixels,take):
        self.take=take;self.current={}
        native=normalize(self.model.encode_image(pixels).float(),dim=-1)
        return native,self.current

    def close(self):
        for hook in self.hooks:hook.remove()

    @torch.inference_mode()
    def suffix(self,states,boundary):
        x=states
        for block in self.visual.transformer.resblocks[boundary:]:x=block(x)
        return normalize((self.visual.ln_post(x[0])@self.visual.proj).float(),dim=-1)

    @torch.inference_mode()
    def interchange(self,bad,good,boundary):
        n=bad.shape[1]
        good_cls=torch.cat([good[:1],bad[1:]],0)
        good_patches=torch.cat([bad[:1],good[1:]],0)
        x=torch.cat([bad,good_cls,good_patches,good],1)
        decoded=self.suffix(x,boundary)
        return dict(zip(['bad','good_cls','good_patches','good'],decoded.split(n)))
