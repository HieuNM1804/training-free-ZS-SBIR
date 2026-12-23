"""Controlled intervention on CLS value broadcasts, preserving QK probabilities."""
import torch
from torch.nn.functional import linear

class FeedbackIntervention:
    def __init__(self,model):
        self.model=model;self.mode='capture';self.start=12;self.reference={};self.handles=[]
        for i,b in enumerate(model.visual.transformer.resblocks):
            self.handles.append(b.attn.register_forward_hook(self.make_hook(i)))

    def make_hook(self,index):
        def hook(module,args,output):
            x=args[0]
            length,batch,width=x.shape
            if self.mode=='capture':
                self.reference[index]=x[0:1].detach().clone()
                return output
            if self.mode=='native' or index<self.start:return output
            # The original module has already computed the unchanged attention.
            q,k,v=linear(x,module.in_proj_weight,module.in_proj_bias).chunk(3,dim=-1)
            heads=module.num_heads;dim=width//heads
            reshape=lambda a:a.permute(1,0,2).reshape(batch,length,heads,dim).permute(0,2,1,3)
            q,k,v=map(reshape,(q,k,v))
            probability=(q.float()@k.float().transpose(-1,-2)/dim**.5).softmax(-1)
            source=v[:,:,0]
            if self.mode=='blank':
                value=linear(self.reference[index],module.in_proj_weight[2*width:],module.in_proj_bias[2*width:])
                replacement=value[0,0].reshape(heads,dim)[None].expand(batch,-1,-1)
            elif self.mode=='zero':replacement=torch.zeros_like(source)
            else:raise ValueError(self.mode)
            delta=probability[:,:,:,0,None]*(replacement-source).float()[:,:,None,:]
            delta[:,:,0]=0 # CLS reading from CLS is unchanged.
            delta=delta.permute(2,0,1,3).reshape(length,batch,width)
            correction=linear(delta,module.out_proj.weight.float(),None).to(output[0].dtype)
            return (output[0]+correction,output[1])
        return hook

    def set(self,mode,start=0):self.mode=mode;self.start=start
    def close(self):
        for handle in self.handles:handle.remove()
