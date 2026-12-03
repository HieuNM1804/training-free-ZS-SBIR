"""Final-block query transplant with original sketch content and self information."""
import math,torch
from torch.nn.functional import linear,normalize

class Reader:
    def __init__(self,model):
        self.model=model;self.visual=model.visual;self.block=self.visual.transformer.resblocks[-1]
        self.hook=self.block.register_forward_pre_hook(self.capture)
    def capture(self,m,a):self.incoming=a[0].detach()
    def close(self):self.hook.remove()

    @torch.inference_mode()
    def extract(self,pixels):
        native=normalize(self.model.encode_image(pixels).float(),dim=-1)
        x=self.incoming;length,batch,width=x.shape;a=self.block.attn;heads=a.num_heads;dim=width//heads
        def shape(t):return t.permute(1,0,2).reshape(batch,length,heads,dim).permute(0,2,1,3)
        q,k,v=map(shape,linear(self.block.ln_1(x),a.in_proj_weight,a.in_proj_bias).chunk(3,-1))
        q=q[:,:,0];full=((q[:,:,None,:]@k.transpose(-1,-2))/math.sqrt(dim)).squeeze(-2).softmax(-1)
        data=dict(native=native,cls=x[0],query=q,keys=k[:,:,1:],values=v[:,:,1:],
            self_value=v[:,:,0],self_mass=full[:,:,:1])
        replay,_=self.route(data,q)
        error=float((replay-native).abs().max());assert error<3e-6,error
        return data,error

    @torch.inference_mode()
    def route(self,data,query,value_permutation=None):
        a=self.block.attn;dim=query.shape[-1]
        attention=((query[:,:,None,:]@data['keys'].transpose(-1,-2))/math.sqrt(dim)).squeeze(-2).softmax(-1)
        values=data['values'] if value_permutation is None else data['values'][:,:,value_permutation]
        pooled=(attention.unsqueeze(-2)@values).squeeze(-2)
        pooled=(1-data['self_mass'])*pooled+data['self_mass']*data['self_value']
        hidden=data['cls']+linear(pooled.flatten(1),a.out_proj.weight,a.out_proj.bias)
        hidden=hidden+self.block.mlp(self.block.ln_2(hidden))
        output=normalize((self.visual.ln_post(hidden)@self.visual.proj).float(),dim=-1)
        return output,attention
