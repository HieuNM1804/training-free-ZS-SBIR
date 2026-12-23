"""Single-site causal ablations of frozen visual MLP residual contributions."""
import torch

class MLPPathIntervention:
    def __init__(self,model):
        self.site=None;self.role='native';self.handles=[]
        for i,block in enumerate(model.visual.transformer.resblocks):
            self.handles.append(block.mlp.register_forward_hook(self.hook(i)))

    def hook(self,index):
        def run(module,args,output):
            if self.site!=index or self.role=='native':return output
            result=output.clone()
            if self.role=='cls':result[0]=0
            elif self.role=='patch':result[1:]=0
            else:raise ValueError(self.role)
            return result
        return run

    def set(self,role,site):self.role=role;self.site=site
    def close(self):
        for handle in self.handles:handle.remove()
