"""TraceCLIP equations 1–2 pooled over patches; no model intervention."""
import torch
from torch.nn.functional import linear,normalize

class ContributionReadout:
    def __init__(self,model):
        self.model=model;self.feature=None;self.max_error=0.
        self.handle=model.visual.transformer.resblocks[-1].attn.register_forward_hook(self.capture)

    def capture(self,module,args,output):
        x=args[0];length,batch,width=x.shape
        heads=module.num_heads;dim=width//heads
        def reshape(v):
            return v.permute(1,0,2).reshape(batch,length,heads,dim).permute(0,2,1,3)
        q,k,v=map(reshape,linear(x,module.in_proj_weight,module.in_proj_bias).chunk(3,-1))
        a=(q[:,:,:1]@k.transpose(-1,-2)/dim**.5).softmax(-1)
        value_bias=module.in_proj_bias[2*width:].reshape(heads,dim)
        vb=v-value_bias[None,:,None,:]
        weighted=(a[:,:,:,1:]@vb[:,:,1:]).reshape(batch,width)
        self.feature=normalize(linear(weighted,module.out_proj.weight,None)@self.model.visual.proj,dim=-1)
        all_source=(a@vb).reshape(batch,width)
        reconstructed=linear(all_source+value_bias.reshape(1,width),module.out_proj.weight,module.out_proj.bias)
        error=(reconstructed-output[0][0]).abs().max().item()
        self.max_error=max(self.max_error,error)
        assert error<1e-4,error

    def close(self):self.handle.remove()
