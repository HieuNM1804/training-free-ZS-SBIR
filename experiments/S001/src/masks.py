"""Raster stroke interventions. No path, ID, label or gallery enters this module."""
import hashlib
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

def render(img):
    inv=(255-img).reshape(-1,3)
    ids=np.flatnonzero(inv.max(1)); y,x=np.unravel_index(ids,img.shape[:2]);n=len(x)
    seed=int.from_bytes(hashlib.sha256(img.tobytes()).digest()[:8],'little')^42
    rng=np.random.default_rng(seed)
    if n==0:return np.broadcast_to(img,(33,*img.shape)).copy(),np.array([0,0,0,0])
    mass=inv[ids].sum(1,dtype=np.int64);total=int(mass.sum());quota=round(total/8)
    def erase(order):
        c=mass[order].cumsum(); k=int(np.searchsorted(c,quota));j=ids[order[k]]
        result=inv.copy();result[ids[order[:k]]]=0
        left=int(c[k])-quota
        val=inv[j].astype(float)*left/int(mass[order[k]])
        part=np.floor(val).astype(int);part[np.argsort(part-val)[:left-int(part.sum())]]+=1
        result[j]=part
        return (255-result).reshape(img.shape)
    pos=np.full(img.shape[:2],-1,dtype='i');pos[y,x]=np.arange(n)
    pad=np.pad(pos,1,constant_values=-1)
    v=pad[y[:,None]+[1,2,2,2],x[:,None]+[2,0,1,2]]
    i,j=np.where(v>=0);other=v[i,j]
    g=coo_matrix((np.where(j%2==0,1.,2**.5),(i,other)),shape=(n,n)).tocsr()
    a=np.searchsorted(mass.cumsum(),(np.arange(8)+rng.random(8))*total/8,side='right')
    ds=dijkstra(g,indices=a,directed=False)
    euclid=(x[None,:]-x[a,None])**2+(y[None,:]-y[a,None])**2
    disconnected=~np.isfinite(ds)
    ds[disconnected]=1e6+euclid[disconnected]
    orders=[ds.argsort(1,kind='stable'),[rng.permutation(n) for j in range(16)],euclid.argsort(1,kind='stable')]
    out=np.stack([img]+[erase(o) for block in orders for o in block])
    removed=total-(255-out[1:]).sum((1,2,3),dtype=np.int64)
    assert np.all(removed==quota)
    return out,np.array([n,total,quota,int(((~disconnected)@mass<quota).sum())])
