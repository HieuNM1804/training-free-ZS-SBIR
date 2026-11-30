"""Exact FINCH connected components; no approximate neighbor dependencies."""
import numpy as np
import torch
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from torch.nn.functional import normalize

def first_neighbors(x):
    z=normalize(x,dim=1);ids=[];dist=[]
    for lo in range(0,len(x),512):
        hi=min(lo+512,len(x));a=z[lo:hi]@z.T
        a[torch.arange(hi-lo,device=x.device),torch.arange(lo,hi,device=x.device)]=-torch.inf
        values,index=a.max(1);ids.append(index.cpu());dist.append((1-values).cpu())
    return torch.cat(ids).numpy(),torch.cat(dist).numpy()

def components(nn,dist,threshold=None):
    rows=np.arange(len(nn));keep=np.ones(len(nn),dtype=bool) if threshold is None else dist<=threshold
    a=sp.csr_matrix((np.ones(int(keep.sum())),(rows[keep],nn[keep])),shape=(len(nn),len(nn)))
    n,y=connected_components(a,directed=True,connection='weak')
    return torch.from_numpy(y.copy()).long(),n

def means(x,y):
    y=y.to(x.device);n=int(y.max())+1
    return x.new_zeros(n,x.shape[1]).index_add_(0,y,x)/torch.bincount(y,minlength=n)[:,None]

def hierarchy(x):
    nn,dist=first_neighbors(x);labels,count=components(nn,dist);threshold=float(dist.max())
    levels=[labels];counts=[count];previous=count
    while count>1:
        # Author code stores thresholded edges as explicit CSR zeros. SciPy
        # connected_components still treats those entries as graph edges.
        # Reproduce the released implementation's effective connectivity.
        mean=means(x,labels);nn,dist=first_neighbors(mean);merged,count=components(nn,dist)
        if count==1 or previous-count<=1:break
        labels=merged[labels];levels.append(labels);counts.append(count);previous=count
    return levels,dict(counts=counts,recorded_initial_threshold=threshold,
        threshold_removes_edges=False,author_explicit_zero_behavior=True)

def verify_components():
    nn=np.array([1,0,1,4,3,4,7,6,7]);n=len(nn)
    directed=sp.csr_matrix((np.ones(n),(np.arange(n),nn)),shape=(n,n))
    paper=directed+directed.T+directed@directed.T
    _,a=connected_components(paper,directed=False)
    b,_=components(nn,np.zeros(n))
    assert np.array_equal(a[:,None]==a[None,:],b.numpy()[:,None]==b.numpy()[None,:])
    return dict(shared_neighbor_components_equal=True)
