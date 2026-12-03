import torch

def scores(ids):
    points=torch.stack([ids//7,ids%7],-1).double()/6
    distances=(points[:,:,:,None]-points[:,:,None,:]).norm(dim=-1)
    shape=ids.shape[:-1];n=ids.shape[-1]
    chosen=torch.zeros_like(ids,dtype=torch.bool);chosen[...,0]=True
    nearest=distances[...,0,:].clone();length=torch.zeros(shape,device=ids.device,dtype=torch.float64)
    for _ in range(n-1):
        val,index=nearest.masked_fill(chosen,torch.inf).min(-1)
        length+=val;chosen.scatter_(-1,index[...,None],True)
        row=distances.gather(-2,index[...,None,None].expand(*shape,1,n)).squeeze(-2)
        nearest=torch.minimum(nearest,row)
    assert chosen.all() and torch.isfinite(length).all()
    return dict(tree_compactness=-length,pair_compactness=-distances.sum((-1,-2))/(n*(n-1)))

def kruskal(points):
    n=len(points);roots=list(range(n));total=0.;used=0
    def root(i):
        while roots[i]!=i:i=roots[i]
        return i
    edges=sorted((float((points[i]-points[j]).norm()),i,j) for i in range(n) for j in range(i))
    for weight,i,j in edges:
        a,b=root(i),root(j)
        if a!=b:
            roots[a]=b;total+=weight;used+=1
            if used==n-1:break
    assert used==n-1
    return total

def verify(ids):
    x=ids[:1,:8];observed=scores(x)
    points=torch.stack([x//7,x%7],-1).double()/6
    expected=torch.tensor([kruskal(p) for p in points[0]],device=x.device,dtype=torch.float64)
    error=float((observed['tree_compactness'][0]+expected).abs().max())
    reverse=scores(x.flip(-1))
    error=max(error,float((reverse['tree_compactness']-observed['tree_compactness']).abs().max()))
    assert error<1e-10,error
    duplicates=scores(torch.zeros_like(x))
    assert duplicates['tree_compactness'].abs().max()==0
    return error
