"""The fixed k8 sum equation, permitting either public candidate vocabulary."""
import torch
from torch.nn.functional import normalize

class QueryModel:
    def __init__(self,constants):
        self.names=('domain','common','input_basis','input_scale','atoms','target','output_basis','output_scale','rotation_left','rotation_right')
        assert set(constants)==set(self.names)
        for name,value in constants.items():
            assert torch.isfinite(value).all() and not value.requires_grad
            setattr(self,name,value.double())
        assert self.atoms.shape==self.target.shape and self.atoms.shape[1]==512
        assert self.atoms.shape[0] in [601,20000]

    @torch.inference_mode()
    def __call__(self,sketches):
        result=[]
        for batch in sketches.split(128):
            q=normalize(batch.double(),dim=-1)
            q=normalize(q-(q@self.domain)@self.domain.T,dim=-1)
            q=normalize(q-(q@self.common)@self.common.T,dim=-1)
            q=normalize((q@self.input_basis)*self.input_scale,dim=-1)
            ids=(q@self.atoms.T).topk(8,dim=-1).indices
            text=self.target[ids].sum(1)
            transported=(q@self.rotation_left)@self.rotation_right
            text=0.9*text+0.1*transported
            text=normalize(((text@self.output_basis)*self.output_scale)@self.output_basis.T,dim=-1)
            result.append(normalize(text,dim=-1).float())
        return torch.cat(result)
