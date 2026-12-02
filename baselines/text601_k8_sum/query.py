"""Fixed k=8, unweighted sum of 601 public concepts, frozen query-only baseline."""
import torch
from torch.nn.functional import normalize

class Baseline:
    required=('domain','common','input_basis','input_scale','atoms','target',
              'output_basis','output_scale','rotation_left','rotation_right')

    def __init__(self,constants):
        assert set(constants)==set(self.required)
        assert all(torch.isfinite(x).all() and not x.requires_grad for x in constants.values())
        for name,value in constants.items():setattr(self,name,value.double())
        assert self.atoms.shape==self.target.shape==(601,512)
        assert self.rotation_left.shape[1]==self.rotation_right.shape[0]==128

    @torch.inference_mode()
    def __call__(self,sketches):
        assert sketches.ndim==2 and sketches.shape[1]==512
        result=[]
        for batch in sketches.split(128):
            query=normalize(batch.double(),dim=-1)
            query=normalize(query-(query@self.domain)@self.domain.T,dim=-1)
            semantic=normalize(query-(query@self.common)@self.common.T,dim=-1)
            query=normalize((semantic@self.input_basis)*self.input_scale,dim=-1)
            ids=(query@self.atoms.T).topk(8,dim=-1).indices
            summed_text=self.target[ids].sum(1)
            transported=(query@self.rotation_left)@self.rotation_right
            text=0.9*summed_text+0.1*transported
            text=normalize(((text@self.output_basis)*self.output_scale)@self.output_basis.T,dim=-1)
            result.append(normalize(text,dim=-1).float())
        return torch.cat(result)
