"""Sparse output-only LAME equations; no model fitting or gradients."""
import torch

def affinity_edges(x,y,exclude_self=False,k=5):
    result=[]
    for lo in range(0,len(x),256):
        scores=x[lo:lo+256]@y.T
        if exclude_self:
            rows=torch.arange(len(scores),device=x.device);scores[rows,lo+rows]=-torch.inf
        result.append(scores.topk(k,dim=1).indices)
    cols=torch.cat(result).reshape(-1)
    rows=torch.arange(len(x),device=x.device).repeat_interleave(k)
    return rows,cols

def matrix(rows,cols,n,weights=None):
    v=torch.ones(len(rows),device=rows.device) if weights is None else weights
    a=torch.sparse_coo_tensor(torch.stack((rows,cols)),v,(n,n)).coalesce()
    return ((a+a.T)/2).coalesce()

def solve(p,w,max_steps=100):
    assert not torch.is_grad_enabled()
    unary=-(p+1e-10).log();y=(-unary).softmax(-1);old=float('inf');energies=[]
    for i in range(max_steps):
        pairwise=torch.sparse.mm(w,y) if w.is_sparse else w@y
        y=(-unary+pairwise).softmax(-1)
        e=float((unary*y-pairwise*y+y*y.clamp_min(1e-20).log()).sum())
        energies.append(e)
        if i>1 and abs(e-old)<=1e-8*abs(old):break
        old=e
    return y,energies

def verify_fixture():
    generator=torch.Generator(device='cuda').manual_seed(42)
    x=torch.randn(32,17,generator=generator,device='cuda');p=x.softmax(-1)
    row,col=affinity_edges(x,x,True,5);w=matrix(row,col,32)
    sparse,_=solve(p,w);dense,_=solve(p,w.to_dense())
    err=float((sparse-dense).abs().max());assert err<2e-6
    identity,_=solve(p,torch.zeros(32,32,device='cuda'))
    err0=float((identity-p).abs().max());assert err0<2e-6
    return dict(sparse_dense_max_error=err,zero_graph_max_error=err0)
