"""Weighted geometric median with explicit vertex optimality checks."""
import torch
from refine import refine

@torch.inference_mode()
def geometric_median(points,weights):
    assert points.ndim==3 and points.shape[1]==8 and weights.shape==points.shape[:2]
    assert points.dtype==weights.dtype==torch.float64
    assert (weights>=0).all() and torch.allclose(weights.sum(-1),torch.ones_like(weights[:,0]))
    difference=points[:,:,None,:]-points[:,None,:,:]
    distance=difference.norm(dim=-1)
    coincident=distance<=1e-12
    force=(difference/distance.clamp_min(1e-12)[:,:,:,None]*weights[:,None,:,None]).sum(2)
    mass=(coincident*weights[:,None,:]).sum(-1)
    vertices=force.norm(dim=-1)<=mass+1e-12
    fixed=vertices.any(-1)
    mean=(weights[:,:,None]*points).sum(1)
    result=mean.clone()
    index=vertices.to(torch.int64).argmax(-1)
    result[fixed]=points[torch.arange(len(points),device=points.device)[fixed],index[fixed]]
    live=torch.where(~fixed)[0];iterations=0
    while len(live) and iterations<128:
        p=points[live];w=weights[live];z=result[live]
        offsets=p-z[:,None,:];dist=offsets.norm(dim=-1)
        near=dist<=1e-12
        inverse=torch.where(near,torch.zeros_like(w),w/dist.clamp_min(1e-12))
        denominator=inverse.sum(-1,keepdim=True)
        proposal=(inverse[:,:,None]*p).sum(1)/denominator.clamp_min(1e-30)
        remainder=(inverse[:,:,None]*offsets).sum(1).norm(dim=-1)
        atom_mass=(w*near).sum(-1)
        ratio=(atom_mass/remainder.clamp_min(1e-30)).clamp_max(1)
        updated=(1-ratio[:,None])*proposal+ratio[:,None]*z
        result[live]=updated
        delta=p-updated[:,None,:];norm=delta.norm(dim=-1)
        touching=norm<=1e-10
        gradient=(w[:,:,None]*delta/norm.clamp_min(1e-10)[:,:,None]*(~touching)[:,:,None]).sum(1).norm(dim=-1)
        violation=(gradient-(w*touching).sum(-1)).clamp_min(0)
        live=live[violation>1e-7];iterations+=1
    if len(live):
        updated,newton_steps=refine(points[live],weights[live],result[live])
        result[live]=updated;iterations+=newton_steps
    difference=points-result[:,None,:];distance=difference.norm(dim=-1)
    near=distance<=1e-9
    gradient=(weights[:,:,None]*difference/distance.clamp_min(1e-9)[:,:,None]*(~near)[:,:,None]).sum(1).norm(dim=-1)
    residual=(gradient-(weights*near).sum(-1)).clamp_min(0)
    original=(weights*(points-mean[:,None,:]).norm(dim=-1)).sum(-1)
    objective=(weights*distance).sum(-1)
    assert torch.isfinite(result).all() and (objective<=original+1e-9).all()
    assert residual.max()<1e-4,float(residual.max())
    return result,dict(iterations=iterations,maximum_optimality_residual=float(residual.max()),vertex_fraction=float(fixed.float().mean()),mean_objective_drop=float((original-objective).mean()))
