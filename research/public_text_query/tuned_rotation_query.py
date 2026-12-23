"""Fixed-text query with user-authorized, unseen-selected k and logit scale."""
import torch
from torch.nn.functional import normalize
from frozen_rotation_query import FrozenRotationQuery

class TunedRotationQuery(FrozenRotationQuery):
    def __init__(self,constants,k=32,beta=30):
        super().__init__(constants,sketch_residual_weight=0.0)
        assert k in [2,4,8,16,32,64,128] and 0<beta<=4096
        assert self.atoms.shape==(601,512)
        self.k=int(k);self.beta=float(beta)

    @torch.inference_mode()
    def __call__(self,sketches):
        assert sketches.ndim==2 and sketches.shape[1]==512
        result=[]
        for batch in sketches.split(128):
            query=normalize(batch.double(),dim=-1)
            query=normalize(query-(query@self.domain)@self.domain.T,dim=-1)
            semantic=normalize(query-(query@self.common)@self.common.T,dim=-1)
            query=normalize((semantic@self.input_basis)*self.input_scale,dim=-1)
            scores,ids=(query@self.atoms.T).topk(self.k,dim=-1)
            weights=(self.beta*scores).softmax(-1)
            posterior=(weights[:,:,None]*self.target[ids]).sum(1)
            transported=(query@self.rotation_left)@self.rotation_right
            text=0.9*posterior+0.1*transported
            text=normalize(((text@self.output_basis)*self.output_scale)@self.output_basis.T,dim=-1)
            result.append(normalize(text,dim=-1).float())
        return torch.cat(result)
