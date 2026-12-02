"""Frozen native CLIP logits select and weight eight public concepts."""
import torch
from torch.nn.functional import normalize
from base_query import QueryModel as Baseline

class NativePosterior(Baseline):
    def __init__(self,constants,source,logit_scale):
        super().__init__(constants)
        assert source.shape==(20000,512) and torch.isfinite(source).all()
        assert not source.requires_grad and 0<logit_scale<1000
        self.source=source.double();self.logit_scale=float(logit_scale)

    @torch.inference_mode()
    def inspect(self,sketches):
        outputs=[];statistics=[]
        for batch in sketches.split(128):
            raw=normalize(batch.double(),dim=-1)
            scores,ids=(raw@self.source.T).topk(8,dim=-1)
            probabilities=(self.logit_scale*scores).softmax(-1)
            weights=8*probabilities
            assert torch.allclose(weights.sum(-1),torch.full_like(scores[:,0],8),atol=1e-10)
            q=normalize(raw-(raw@self.domain)@self.domain.T,dim=-1)
            q=normalize(q-(q@self.common)@self.common.T,dim=-1)
            q=normalize((q@self.input_basis)*self.input_scale,dim=-1)
            text=(weights[:,:,None]*self.target[ids]).sum(1)
            transported=(q@self.rotation_left)@self.rotation_right
            text=0.9*text+0.1*transported
            text=normalize(((text@self.output_basis)*self.output_scale)@self.output_basis.T,dim=-1)
            outputs.append(normalize(text,dim=-1).float())
            entropy=-(probabilities*probabilities.clamp_min(1e-30).log()).sum(-1)
            statistics.append(torch.stack([entropy.exp(),probabilities[:,0],scores[:,0]-scores[:,1]],-1))
        return torch.cat(outputs),torch.cat(statistics)

    def __call__(self,sketches):return self.inspect(sketches)[0]
