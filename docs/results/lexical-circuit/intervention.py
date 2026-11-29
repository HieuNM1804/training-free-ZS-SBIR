"""Activation-only head ablation; immutable checkpoint parameters."""
import torch
from torch.nn.functional import linear

class HeadAblation:
    def __init__(self,model):
        self.selected={};self.max_error=0.;self.handles=[]
        for layer,block in enumerate(model.visual.transformer.resblocks):
            self.handles.append(block.attn.register_forward_hook(self.hook(layer)))

    def set(self,heads=()):
        self.selected={}
        for layer,head in heads:self.selected.setdefault(int(layer),[]).append(int(head))

    def hook(self,layer):
        def run(module,args,output):
            heads=self.selected.get(layer,[])
            if not heads:return output
            x=args[0];length,batch,width=x.shape
            nh=module.num_heads;dim=width//nh
            def shape(z):return z.permute(1,0,2).reshape(batch,length,nh,dim).permute(0,2,1,3)
            q,k,v=map(shape,linear(x,module.in_proj_weight,module.in_proj_bias).chunk(3,-1))
            attention=(q@k.transpose(-1,-2)/dim**.5).softmax(-1)
            pooled=attention@v
            removed=torch.zeros_like(pooled);removed[:,heads]=pooled[:,heads]
            def merge(z):return z.permute(2,0,1,3).reshape(length,batch,width)
            changed=output[0]-linear(merge(removed),module.out_proj.weight,None)
            if self.max_error==0:
                direct=linear(merge(pooled-removed),module.out_proj.weight,module.out_proj.bias)
                error=(changed-direct).abs().max().item();assert error<1e-4,error
                self.max_error=error
            return changed,output[1]
        return run

    def close(self):
        for handle in self.handles:handle.remove()
