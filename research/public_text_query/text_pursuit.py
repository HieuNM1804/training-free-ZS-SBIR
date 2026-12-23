"""Finite positive matching pursuit creates a text-space query without training."""
import torch
from torch.nn.functional import normalize
from text_contrast import TextContrast

class TextPursuit(TextContrast):
    def __init__(self,encoder,words,source_rank=32,target_rank=1):
        super().__init__(encoder,words,source_rank)
        source_axes=self.axes[:,:source_rank]
        self.dictionary=normalize(self.source-(self.source@source_axes)@source_axes.T,dim=-1)
        target_axes=self.target_axes[:,:target_rank]
        self.targets=normalize(self.target.double()-(self.target.double()@target_axes)@target_axes.T,dim=-1)
        self.steps=[1,2,4,8,16]

    def prepare_query(self,sketches):
        axes=self.axes[:,:self.source_rank]
        query=sketches.double()
        return normalize(query-(query@axes)@axes.T,dim=-1)

    @torch.inference_mode()
    def variants(self,sketches):
        residual=self.prepare_query(sketches)
        reconstructed=torch.zeros_like(residual)
        selected=torch.zeros(len(residual),len(self.source),device=residual.device,dtype=torch.bool)
        outputs={}
        for step in range(1,max(self.steps)+1):
            scores=residual@self.dictionary.T
            scores=scores.masked_fill(selected,-torch.inf)
            weights,ids=scores.max(-1)
            weights=weights.clamp_min(0)
            selected.scatter_(1,ids[:,None],True)
            residual=residual-weights[:,None]*self.dictionary[ids]
            reconstructed=reconstructed+weights[:,None]*self.targets[ids]
            if step in self.steps:
                outputs['pursuit_'+str(step)]=normalize(reconstructed,dim=-1).float()
        assert all(torch.isfinite(x).all() and (x.norm(dim=-1)>0.99).all() for x in outputs.values())
        return outputs
