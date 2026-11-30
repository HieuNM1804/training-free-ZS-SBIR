import torch

@torch.inference_mode()
def graph(x,banks,role,k=5,gamma=5):
    n=len(x);c=len(banks[0]);nt=c*len(banks);neighbors=[];weights=[]
    for lo in range(0,n,512):
        z=x[lo:lo+512]@x.T;v,idx=z.topk(k,dim=1)
        t=torch.empty((len(z),k),device=x.device);j=torch.empty((len(z),k),device=x.device,dtype=torch.long)
        rr=role[lo:lo+512]
        for r,bank in enumerate(banks):
            mask=rr==r
            if mask.any():
                tv,ti=(x[lo:lo+512][mask]@bank.T).topk(k,dim=1)
                t[mask]=tv.clamp_min(0).pow(gamma);j[mask]=ti+r*c
        neighbors.append(torch.cat((idx+nt,j),1));weights.append(torch.cat((v.clamp_min(0),t),1))
    knn=torch.cat(neighbors);sim=torch.cat(weights)
    row=torch.arange(n,device=x.device).add(nt)[:,None].expand_as(knn).reshape(-1)
    col=knn.reshape(-1);val=sim.reshape(-1);keep=row!=col
    row,col,val=row[keep],col[keep],val[keep]
    W=torch.sparse_coo_tensor(torch.stack((torch.cat((row,col)),torch.cat((col,row)))),torch.cat((val,val)),(n+nt,n+nt)).coalesce()
    degree=torch.zeros(n+nt,device=x.device).scatter_add_(0,W.indices()[0],W.values())
    inv=degree.clamp_min(1e-30).rsqrt();v=W.values()*inv[W.indices()[0]]*inv[W.indices()[1]]
    S=torch.sparse_coo_tensor(W.indices(),v,W.shape).coalesce().to_sparse_csr()
    meta=dict(nodes=n+nt,edges=int(W._nnz()),text_nodes=nt,isolated_nodes=int((degree==0).sum()),
        image_cross_domain_edges=int((role[(col-nt).clamp_min(0)]!=role[(row-nt).clamp_min(0)])[col>=nt].sum()))
    return S,meta,knn,sim

@torch.inference_mode()
def propagate(S,classes,text_nodes):
    Y=torch.zeros((S.shape[0],classes),device=S.device)
    Y[torch.arange(text_nodes,device=S.device),torch.arange(text_nodes,device=S.device)%classes]=1
    X=Y.clone()
    for _ in range(18):X=Y+.3*torch.sparse.mm(S,X)
    residual=X-Y-.3*torch.sparse.mm(S,X)
    relative=float(residual.double().norm()/Y.double().norm())
    assert relative<2e-6,relative
    out=X[text_nodes:];assert out.min()>=0 and (out.sum(1)>0).all()
    return out/out.sum(1,keepdim=True),dict(relative_linear_residual=relative,iterations=18,gradients=False)

@torch.inference_mode()
def direct(x,bank):
    score=(x@bank.T);v,i=score.topk(5,dim=1);out=torch.zeros_like(score)
    out.scatter_(1,i,v.clamp_min(0).pow(5));return out/out.sum(1,keepdim=True)