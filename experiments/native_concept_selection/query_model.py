"""Use native CLIP image-text scores for support selection, preserving output geometry."""
import torch
from torch.nn.functional import normalize
from query import Baseline

class NativeSelection(Baseline):
    def __init__(self,constants,source):
        super().__init__(constants)
        assert source.shape==(601,512) and torch.isfinite(source).all()
        assert not source.requires_grad
        self.native_source=source.double()

    @torch.inference_mode()
    def inspect(self,sketches):
        outputs=[];statistics=[]
        for batch in sketches.split(128):
            raw=normalize(batch.double(),dim=-1)
            ids=(raw@self.native_source.T).topk(8,dim=-1).indices
            q=normalize(raw-(raw@self.domain)@self.domain.T,dim=-1)
            q=normalize(q-(q@self.common)@self.common.T,dim=-1)
            q=normalize((q@self.input_basis)*self.input_scale,dim=-1)
            previous=(q@self.atoms.T).topk(8,dim=-1).indices
            text=self.target[ids].sum(1)
            transported=(q@self.rotation_left)@self.rotation_right
            text=0.9*text+0.1*transported
            text=normalize(((text@self.output_basis)*self.output_scale)@self.output_basis.T,dim=-1)
            outputs.append(normalize(text,dim=-1).float())
            overlap=(ids[:,:,None]==previous[:,None,:]).any(-1).float().mean(-1)
            statistics.append(overlap[:,None])
        return torch.cat(outputs),torch.cat(statistics)

    def __call__(self,sketches):return self.inspect(sketches)[0]
