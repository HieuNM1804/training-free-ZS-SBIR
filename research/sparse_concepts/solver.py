"""Batched nonnegative LASSO by ADMM, with a fixed concept dictionary.

Objective: one half squared reconstruction error plus lambda times L1 norm.
This estimates per-image coefficients; encoder and dictionary remain fixed.
"""
import torch

@torch.inference_mode()
def solve(images,dictionary,penalty,steps=600,tolerance=1e-4,rho=1.):
    gram=dictionary@dictionary.T
    system=gram+rho*torch.eye(len(gram),device=gram.device,dtype=gram.dtype)
    inverse=torch.linalg.inv(system)
    output=[];residuals=[];iterations=[]
    for batch in images.split(2048):
        rhs=batch@dictionary.T
        z=torch.zeros_like(rhs);dual=torch.zeros_like(z)
        for step in range(steps):
            x=(rhs+rho*(z-dual))@inverse
            z=(x+dual-penalty/rho).clamp_min(0)
            dual+=x-z
            if (step+1)%25==0:
                derivative=z@gram-rhs+penalty
                residual=torch.where(z>1e-6,derivative.abs(),(-derivative).clamp_min(0)).max()
                if residual<tolerance:break
        derivative=z@gram-rhs+penalty
        residuals.append(torch.where(z>1e-6,derivative.abs(),(-derivative).clamp_min(0)).max().item())
        iterations.append(step+1);output.append(z)
    result=torch.cat(output)
    return result,{'kkt_max':max(residuals),'iterations_max':max(iterations),
                   'nonzero_mean':(result>1e-5).float().sum(1).mean().item(),
                   'empty_fraction':(result.sum(1)==0).float().mean().item()}

@torch.inference_mode()
def verify():
    torch.manual_seed(42)
    x=torch.randn(32,16,device='cuda')
    dictionary=torch.eye(16,device='cuda')
    got,stats=solve(x,dictionary,.1,tolerance=1e-6)
    error=(got-(x-.1).clamp_min(0)).abs().max().item()
    assert error<1e-5,(error,stats)
    return error
