"""Controlled tests of frozen MLP activation gates, not a proposed method."""
import torch

class GateDiagnosis:
    def __init__(self,model):
        self.mode='native';self.site=9;self.handles=[]
        for i,block in enumerate(model.visual.transformer.resblocks):
            self.handles.append(block.mlp.gelu.register_forward_hook(self.hook(i)))

    def hook(self,index):
        def run(module,args,output):
            if self.mode=='native' or index!=self.site:return output
            x=args[0]
            if self.mode=='soft':z=x*torch.sigmoid(.851*x)
            elif self.mode=='sharp':z=x*torch.sigmoid(3.404*x)
            elif self.mode=='odd':z=x*.5
            elif self.mode=='even':z=output-x*.5
            elif self.mode=='identity':z=x*.5+(output-x*.5)
            else:raise ValueError(self.mode)
            z=z.clone();z[0]=output[0]
            return z
        return run

    def set(self,mode,site):self.mode=mode;self.site=site
    def close(self):
        for handle in self.handles:handle.remove()
