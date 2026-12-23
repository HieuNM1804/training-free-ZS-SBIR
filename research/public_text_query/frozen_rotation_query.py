"""Frozen public-text geometry; independent sketch input, unchanged RGB gallery."""
import torch
from torch.nn.functional import normalize

class FrozenRotationQuery:
    required=('domain','common','input_basis','input_scale','atoms','target',
              'output_basis','output_scale','rotation_left','rotation_right')

    def __init__(self,constants,sketch_residual_weight=0.1):
        assert sketch_residual_weight in (0.0,0.1)
        self.sketch_residual_weight=float(sketch_residual_weight)
        assert set(constants)==set(self.required)
        assert all(torch.isfinite(x).all() and not x.requires_grad for x in constants.values())
        for name,value in constants.items():setattr(self,name,value.double())
        assert self.atoms.shape==self.target.shape and self.atoms.shape[1]==512
        assert self.rotation_left.shape[1]==self.rotation_right.shape[0]==128

    @torch.inference_mode()
    def __call__(self,sketches):
        assert sketches.ndim==2 and sketches.shape[1]==512 and torch.isfinite(sketches).all()
        result=[]
        for batch in sketches.split(128):
            query=normalize(batch.double(),dim=-1)
            query=normalize(query-(query@self.domain)@self.domain.T,dim=-1)
            semantic=normalize(query-(query@self.common)@self.common.T,dim=-1)
            query=normalize((semantic@self.input_basis)*self.input_scale,dim=-1)
            scores,ids=(query@self.atoms.T).topk(32,dim=-1)
            weights=(30*scores).softmax(-1)
            posterior=(weights[:,:,None]*self.target[ids]).sum(1)
            transported=(query@self.rotation_left)@self.rotation_right
            text=0.9*posterior+0.1*transported
            text=normalize(((text@self.output_basis)*self.output_scale)@self.output_basis.T,dim=-1)
            result.append(normalize(text+self.sketch_residual_weight*semantic,dim=-1).float())
        return torch.cat(result)
