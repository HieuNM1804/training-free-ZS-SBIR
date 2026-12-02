"""Safeguarded Newton refinement in the affine span of eight fixed points."""
import torch

@torch.inference_mode()
def refine(points,weights,estimate):
    origin=points[:,0]
    basis=torch.linalg.qr((points[:,1:]-origin[:,None]).transpose(1,2),mode='reduced').Q
    coords=(points-origin[:,None])@basis
    z=((estimate-origin)[:,None]@basis).squeeze(1)
    eye=torch.eye(7,device=z.device,dtype=z.dtype)[None]
    live=torch.arange(len(z),device=z.device)
    count=0
    while len(live) and count<128:
        p=coords[live];w=weights[live];current=z[live]
        delta=current[:,None]-p;distance=delta.norm(dim=-1).clamp_min(1e-15)
        inverse=w/distance
        gradient=(inverse[:,:,None]*delta).sum(1)
        active=gradient.norm(dim=-1)>1e-8
        live=live[active]
        if not len(live):break
        p=p[active];w=w[active];current=current[active]
        delta=delta[active];distance=distance[active];inverse=inverse[active];gradient=gradient[active]
        hessian=inverse.sum(-1)[:,None,None]*eye
        hessian=hessian-torch.einsum('bi,bij,bik->bjk',w/distance.pow(3),delta,delta)
        regularizer=hessian.diagonal(dim1=1,dim2=2).abs().mean(-1).clamp_min(1)*1e-13
        step,info=torch.linalg.solve_ex(hessian+regularizer[:,None,None]*eye,gradient[:,:,None])
        step=step.squeeze(-1)
        bad=(info!=0)|(~torch.isfinite(step).all(-1))|((step*gradient).sum(-1)<=0)
        step[bad]=gradient[bad]/inverse[bad].sum(-1,keepdim=True)
        objective=(w*distance).sum(-1);decrease=(step*gradient).sum(-1)
        length=torch.ones(len(live),device=z.device,dtype=z.dtype)
        accepted=torch.zeros(len(live),device=z.device,dtype=torch.bool)
        for _ in range(50):
            candidate=current-length[:,None]*step
            value=(w*(candidate[:,None]-p).norm(dim=-1)).sum(-1)
            valid=value<=objective-1e-4*length*decrease+1e-14
            accepted|=valid
            if accepted.all():break
            length=torch.where(accepted,length,length/2)
        z[live]=torch.where(accepted[:,None],candidate,current)
        count+=1
    return origin+(basis@z[:,:,None]).squeeze(-1),count
