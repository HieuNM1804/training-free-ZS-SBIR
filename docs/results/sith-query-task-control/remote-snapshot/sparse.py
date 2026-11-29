"""Small exact active-support NNLS and coherent matching pursuit, no autograd."""
import torch

def nnls(basis,target):
    b=basis.double();x=target.double();batch,k,_=b.shape
    gram=b@b.transpose(-1,-2);rhs=(b@x[:,:,None]).squeeze(-1)
    best=torch.zeros_like(rhs);cost=torch.zeros(batch,device=b.device,dtype=b.dtype)
    for bits in range(1,1<<k):
        ids=[j for j in range(k) if bits&(1<<j)]
        small=gram[:,ids][:,:,ids];right=rhs[:,ids]
        w=(torch.linalg.pinv(small,rtol=1e-10)@right[:,:,None]).squeeze(-1)
        feasible=(w>=-1e-8).all(-1)
        trial=torch.zeros_like(rhs);trial[:,ids]=w.clamp_min(0)
        value=((trial@torch.ones(k,1,device=b.device,dtype=b.dtype))*0).squeeze(-1)
        value=(trial*(gram@trial[:,:,None]).squeeze(-1)).sum(-1)-2*(trial*rhs).sum(-1)
        keep=feasible&(value<cost)
        best=torch.where(keep[:,None],trial,best);cost=torch.where(keep,value,cost)
    derivative=(gram@best[:,:,None]).squeeze(-1)-rhs
    residual=torch.where(best>1e-7,derivative.abs(),(-derivative).clamp_min(0)).max()
    assert residual<1e-5,float(residual)
    return best.float(),float(residual)

def comp(target,dictionary,k=5,coherence=.3):
    selected=[];residual=target.clone();maximum=0.
    for step in range(k):
        score=residual@dictionary.T
        if selected:
            ids=torch.stack(selected,1)
            score+=coherence*(dictionary[ids].mean(1)@dictionary.T)
            score.scatter_(1,ids,-torch.inf)
        selected.append(score.argmax(-1));ids=torch.stack(selected,1)
        weights,error=nnls(dictionary[ids],target);maximum=max(maximum,error)
        residual=target-(weights[:,:,None]*dictionary[ids]).sum(1)
    return ids,weights,{'kkt_max':maximum,'residual_mean':residual.norm(dim=-1).mean().item()}

def verify():
    torch.manual_seed(42)
    b=torch.eye(5,device='cuda')[None].expand(8,-1,-1)
    x=torch.randn(8,5,device='cuda');w,error=nnls(b,x)
    exact=(w-x.clamp_min(0)).abs().max().item();assert exact<1e-6
    return {'orthogonal_max_error':exact,'kkt_max':error}
