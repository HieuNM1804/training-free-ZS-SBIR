"""Exact eight-variable NNLS by enumerating every possible active set."""
import torch

@torch.inference_mode()
def solve(gram,rhs):
    assert gram.shape==(len(rhs),8,8) and rhs.shape[1]==8
    assert gram.dtype==rhs.dtype==torch.float64
    masks=((torch.arange(256,device=rhs.device)[:,None]>>torch.arange(8,device=rhs.device))&1).bool()
    active=masks.to(rhs.dtype)
    matrices=gram[:,None]*active[None,:,None,:]*active[None,:,:,None]
    matrices=matrices+torch.diag_embed(1-active)[None]
    vectors=rhs[:,None,:]*active[None]
    solutions,info=torch.linalg.solve_ex(matrices,vectors[:,:,:,None],check_errors=False)
    solutions=solutions.squeeze(-1)
    valid=(info==0)&torch.isfinite(solutions).all(-1)&(solutions>=-1e-10).all(-1)
    solutions=solutions.clamp_min(0)
    objective=(solutions*(gram[:,None]@solutions[:,:,:,None]).squeeze(-1)).sum(-1)-2*(solutions*rhs[:,None]).sum(-1)
    objective=objective.masked_fill(~valid,torch.inf)
    best=objective.argmin(-1)
    result=solutions[torch.arange(len(rhs),device=rhs.device),best]
    derivative=(gram@result[:,:,None]).squeeze(-1)-rhs
    kkt=torch.where(result>1e-8,derivative.abs(),(-derivative).clamp_min(0)).amax()
    assert torch.isfinite(result).all() and kkt<1e-6,float(kkt)
    return result,float(kkt)
