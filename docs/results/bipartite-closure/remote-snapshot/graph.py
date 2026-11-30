import numpy as np
import torch
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

def components(rows,columns,size):
    a=sp.csr_matrix((np.ones(len(rows)),(rows,columns)),shape=(size,size))
    count,y=connected_components(a,directed=True,connection='weak')
    return torch.from_numpy(y.copy()).long(),count

def build(q,g):
    compatibility=q@g.T;n,m=len(q),len(g)
    q_to_g=compatibility.argmax(1).cpu().numpy();g_to_q=compatibility.argmax(0).cpu().numpy()
    rows=np.concatenate((np.arange(n),n+np.arange(m)))
    columns=np.concatenate((n+q_to_g,g_to_q))
    joint,count=components(rows,columns,n+m)
    reciprocal=g_to_q[q_to_g]==np.arange(n)
    rec_rows=np.arange(n)[reciprocal];rec_columns=n+q_to_g[reciprocal]
    rec,rec_count=components(rec_rows,rec_columns,n+m)
    permutation=torch.randperm(m,generator=torch.Generator().manual_seed(137)).numpy()
    rename=np.concatenate((np.arange(n),n+permutation))
    perm,perm_count=components(rename[rows],rename[columns],n+m)
    assert count==perm_count
    # Every connected component is mapped to one unique permuted component.
    mapping={}
    for old,new in zip(joint.tolist(),perm[torch.from_numpy(rename)].tolist()):
        if old in mapping:assert mapping[old]==new
        else:mapping[old]=new
    assert len(set(mapping.values()))==count
    result=dict(closure=(joint[:n],joint[n:]),reciprocal=(rec[:n],rec[n:]),permuted=(perm[:n],perm[n:]))
    info=dict(sketch_groups=n,photo_groups=m,components=count,reciprocal_pairs=int(reciprocal.sum()),
        reciprocal_components=rec_count,permuted_components=perm_count,permutation=permutation.tolist(),
        relabeling_verified=True,largest_component=int(torch.bincount(joint).max()),
        q_to_g=q_to_g.tolist(),g_to_q=g_to_q.tolist())
    return result,info
