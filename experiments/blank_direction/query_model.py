"""Remove a fixed empty-image direction only from source concept ranking."""
import torch
from torch.nn.functional import normalize
from query import Baseline

class BlankDirectionQuery(Baseline):
    def geometry(self,value):
        value=normalize(value.double(),dim=-1)
        value=normalize(value-(value@self.domain)@self.domain.T,dim=-1)
        value=normalize(value-(value@self.common)@self.common.T,dim=-1)
        return normalize((value@self.input_basis)*self.input_scale,dim=-1)

    @torch.inference_mode()
    def __init__(self,constants,blank_feature):
        super().__init__(constants)
        self.blank=self.geometry(blank_feature)
        assert self.blank.shape==(1,512) and torch.isfinite(self.blank).all()
        self.blank_scores=self.blank@self.atoms.T

    @torch.inference_mode()
    def inspect(self,sketches):
        outputs=[];statistics=[]
        for batch in sketches.split(128):
            q=self.geometry(batch)
            scores=q@self.atoms.T;alignment=q@self.blank.T
            corrected=scores-alignment*self.blank_scores
            ids=corrected.topk(8,dim=-1).indices
            original=scores.topk(8,dim=-1).indices
            text=self.target[ids].sum(1)
            transported=(q@self.rotation_left)@self.rotation_right
            text=0.9*text+0.1*transported
            text=normalize(((text@self.output_basis)*self.output_scale)@self.output_basis.T,dim=-1)
            outputs.append(normalize(text,dim=-1).float())
            overlap=(ids[:,:,None]==original[:,None,:]).any(-1).float().mean(-1)
            statistics.append(torch.stack([alignment[:,0],overlap],-1))
        return torch.cat(outputs),torch.cat(statistics)

    def __call__(self,sketches):return self.inspect(sketches)[0]
