"""Raw token contribution readout; no attribution through final LayerNorm."""
import torch
from torch.nn.functional import linear,normalize

class NounReadout:
    def __init__(self,model):
        self.model=model;self.pos=None;self.mask=None;self.values={}
        self.max_attention_error=0.;self.max_additive_error=0.
        self.handle=model.transformer.resblocks[-1].attn.register_forward_hook(self.capture)

    def capture(self,module,args,output):
        x=args[0];length,batch,width=x.shape;nh=module.num_heads;dim=width//nh
        def shape(z):return z.permute(1,0,2).reshape(batch,length,nh,dim).permute(0,2,1,3)
        q,k,v=map(shape,linear(x,module.in_proj_weight,module.in_proj_bias).chunk(3,-1))
        index=self.pos[:,None,None,None].expand(batch,nh,1,dim)
        q=q.gather(2,index);scores=q@k.transpose(-1,-2)/dim**.5
        future=torch.arange(length,device=x.device)[None,:]>self.pos[:,None]
        a=scores.masked_fill(future[:,None,None,:],float('-inf')).softmax(-1)
        bias=module.in_proj_bias[2*width:].reshape(nh,dim)
        vb=v-bias[None,:,None,:]
        noun=(a*self.mask[:,None,None,:])@vb
        complement=(a*(~self.mask)[:,None,None,:])@vb
        all_source=a@vb
        reconstructed=linear(all_source.reshape(batch,width)+bias.reshape(1,width),module.out_proj.weight,module.out_proj.bias)
        expected=output[0][self.pos,torch.arange(batch,device=x.device)]
        error=(reconstructed-expected).abs().max().item()
        additive=(noun+complement-all_source).abs().max().item()
        self.max_attention_error=max(error,self.max_attention_error)
        self.max_additive_error=max(additive,self.max_additive_error)
        assert error<1e-4 and additive<1e-5,(error,additive)
        self.values={}
        for name,z in (('noun',noun),('all_source',all_source)):
            projected=linear(z.reshape(batch,width),module.out_proj.weight,None)@self.model.text_projection
            assert (projected.norm(dim=-1)>1e-8).all()
            self.values[name]=normalize(projected,dim=-1)

    def close(self):self.handle.remove()
