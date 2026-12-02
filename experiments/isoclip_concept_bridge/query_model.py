"""A fixed spectral concept selector; final RGB retrieval geometry is unchanged."""
import torch
from torch.nn.functional import normalize
from query import Baseline

class SpectralConceptBridge(Baseline):
    def __init__(self,constants,maps,logit_scale):
        super().__init__(constants)
        self.image_map=maps['image_map'].double()
        self.source=maps['source'].double()
        self.logit_scale=float(logit_scale)

    @torch.inference_mode()
    def __call__(self,sketches):
        outputs=[]
        for batch in sketches.split(128):
            raw=normalize(batch.double(),dim=-1)
            semantic=normalize(raw@self.image_map,dim=-1)
            scores,ids=(semantic@self.source.T).topk(8,dim=-1)
            weights=8*(self.logit_scale*scores).softmax(-1)
            q=normalize(raw-(raw@self.domain)@self.domain.T,dim=-1)
            q=normalize(q-(q@self.common)@self.common.T,dim=-1)
            q=normalize((q@self.input_basis)*self.input_scale,dim=-1)
            text=(weights[:,:,None]*self.target[ids]).sum(1)
            transported=(q@self.rotation_left)@self.rotation_right
            text=.9*text+.1*transported
            text=normalize(((text@self.output_basis)*self.output_scale)@self.output_basis.T,dim=-1)
            outputs.append(normalize(text,dim=-1).float())
        return torch.cat(outputs)
