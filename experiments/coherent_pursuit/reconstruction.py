"""SITH-inspired coherent nonnegative pursuit over public text atoms."""
import torch
from torch.nn.functional import normalize
from query import Baseline
from solver import solve

class ReconstructionQuery(Baseline):
    @torch.inference_mode()
    def inspect(self,sketches):
        outputs=[];statistics=[];maximum_kkt=0.0
        for batch in sketches.split(32):
            q=normalize(batch.double(),dim=-1)
            q=normalize(q-(q@self.domain)@self.domain.T,dim=-1)
            q=normalize(q-(q@self.common)@self.common.T,dim=-1)
            q=normalize((q@self.input_basis)*self.input_scale,dim=-1)
            initial=(q@self.atoms.T).topk(8,dim=-1).indices
            residual=q.clone();used=torch.zeros(len(q),601,dtype=torch.bool,device=q.device)
            selected=torch.zeros(len(q),8,512,dtype=q.dtype,device=q.device)
            ids=torch.zeros(len(q),8,dtype=torch.long,device=q.device)
            previous=residual.square().sum(-1)
            for step in range(8):
                scores=residual@self.atoms.T
                if step:
                    coherence=(selected[:,:step]@self.atoms.T).mean(1)
                    scores=scores+0.3*coherence
                scores=scores.masked_fill(used,-torch.inf)
                index=scores.argmax(-1);ids[:,step]=index
                used.scatter_(1,index[:,None],True);selected[:,step]=self.atoms[index]
                gram=selected@selected.transpose(1,2)
                rhs=(selected*q[:,None,:]).sum(-1)
                coefficient,kkt=solve(gram,rhs);maximum_kkt=max(maximum_kkt,kkt)
                residual=q-(coefficient[:,:,None]*selected).sum(1)
                objective=residual.square().sum(-1)
                assert (objective<=previous+1e-9).all()
                previous=objective
            total=coefficient.sum(-1,keepdim=True);fallback=total<=1e-12
            weights=torch.where(fallback,torch.ones_like(coefficient),8*coefficient/total.clamp_min(1e-12))
            text=(weights[:,:,None]*self.target[ids]).sum(1)
            transported=(q@self.rotation_left)@self.rotation_right
            text=0.9*text+0.1*transported
            text=normalize(((text@self.output_basis)*self.output_scale)@self.output_basis.T,dim=-1)
            outputs.append(normalize(text,dim=-1).float())
            probability=weights/8
            effective=(-(probability*probability.clamp_min(1e-30).log()).sum(-1)).exp()
            overlap=(ids[:,:,None]==initial[:,None,:]).any(-1).float().mean(-1)
            statistics.append(torch.stack([(coefficient>1e-8).sum(-1),effective,residual.norm(dim=-1),fallback[:,0],overlap],-1))
        return torch.cat(outputs),torch.cat(statistics),maximum_kkt

    def __call__(self,sketches):return self.inspect(sketches)[0]
