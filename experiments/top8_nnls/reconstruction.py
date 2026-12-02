"""Replace equal top-eight coefficients by an exact, query-local NNLS solve."""
import torch
from torch.nn.functional import normalize
from query import Baseline
from solver import solve

class ReconstructionQuery(Baseline):
    @torch.inference_mode()
    def inspect(self,sketches):
        outputs=[];statistics=[];maximum_kkt=0.0
        for batch in sketches.split(64):
            q=normalize(batch.double(),dim=-1)
            q=normalize(q-(q@self.domain)@self.domain.T,dim=-1)
            q=normalize(q-(q@self.common)@self.common.T,dim=-1)
            q=normalize((q@self.input_basis)*self.input_scale,dim=-1)
            scores,ids=(q@self.atoms.T).topk(8,dim=-1)
            atoms=self.atoms[ids];gram=atoms@atoms.transpose(1,2)
            coefficient,kkt=solve(gram,scores);maximum_kkt=max(maximum_kkt,kkt)
            total=coefficient.sum(-1,keepdim=True)
            fallback=total<=1e-12
            weights=torch.where(fallback,torch.ones_like(coefficient),8*coefficient/total.clamp_min(1e-12))
            assert torch.allclose(weights.sum(-1),torch.full_like(total[:,0],8),atol=1e-9)
            text=(weights[:,:,None]*self.target[ids]).sum(1)
            transported=(q@self.rotation_left)@self.rotation_right
            text=0.9*text+0.1*transported
            text=normalize(((text@self.output_basis)*self.output_scale)@self.output_basis.T,dim=-1)
            outputs.append(normalize(text,dim=-1).float())
            reconstructed=(coefficient[:,:,None]*atoms).sum(1)
            residual=(q-reconstructed).norm(dim=-1)
            probabilities=weights/8
            effective=(-(probabilities*probabilities.clamp_min(1e-30).log()).sum(-1)).exp()
            statistics.append(torch.stack([(coefficient>1e-8).sum(-1),effective,residual,fallback[:,0]],-1))
        return torch.cat(outputs),torch.cat(statistics),maximum_kkt

    def __call__(self,sketches):return self.inspect(sketches)[0]
