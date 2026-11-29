"""Inference-only SITH-style spectral gains with unchanged model parameters."""
import torch
from torch.nn.functional import linear

class SpectralIntervention:
    def __init__(self,model,prepared):
        self.parts=prepared;self.active=None;self.handles=[]
        for index in prepared:
            self.handles.append(model.visual.transformer.resblocks[index].attn.register_forward_hook(self.hook(index)))

    def set(self,active):self.active=active

    def hook(self,index):
        def apply(module,args,output):
            if self.active is None:return output
            x=args[0].float();length,batch,width=x.shape
            heads=module.num_heads;dim=width//heads
            q,k,_=linear(x,module.in_proj_weight.float(),module.in_proj_bias.float()).chunk(3,-1)
            value=linear(x,module.in_proj_weight[2*width:].float(),None)
            reshape=lambda y:y.permute(1,0,2).reshape(batch,length,heads,dim).permute(0,2,1,3)
            attention=(reshape(q)@reshape(k).transpose(-1,-2)/dim**.5).softmax(-1)
            pooled=attention@reshape(value)
            part=self.parts[index]
            coordinates=torch.einsum('bhld,hsd->bhls',pooled,part['t'])
            adjusted=coordinates*(self.active[index]-1)[:,:,None,:]
            correction=torch.einsum('bhls,hws->lbw',adjusted,part['u'])
            return output[0]+correction.to(output[0].dtype),output[1]
        return apply

    def close(self):
        for handle in self.handles:handle.remove()

def explicit_check(part):
    torch.manual_seed(42)
    h,w,s=part['u'].shape
    values=torch.randn(2,h,7,s,device='cuda')
    gains=torch.rand(2,h,s,device='cuda')+.8
    left=torch.einsum('bhld,hsd->bhls',values,part['t'])*(gains-1)[:,:,None]
    actual=torch.einsum('bhls,hws->blw',left,part['u'])
    matrices=torch.einsum('hws,bhs,hsd->bhwd',part['u'],gains-1,part['t'])
    expected=torch.einsum('bhld,bhwd->blw',values,matrices)
    error=(actual-expected).abs().max().item()
    assert error<1e-5,error
    return error
