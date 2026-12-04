import numpy as np
import torch
from scipy.optimize import nnls
from torch.nn.functional import normalize

from certificate import photo_witness,requested_costs


def test_witness_and_strict_source_radius_predicate():
    rng=np.random.default_rng(74)
    a=rng.normal(size=(12,8));a/=np.linalg.norm(a,axis=1,keepdims=True)
    u=rng.normal(size=(5,8));u/=np.linalg.norm(u,axis=1,keepdims=True)
    g=normalize(torch.tensor(rng.normal(size=(32,8)),dtype=torch.float64))
    t=torch.tensor(a)
    h,r,s,competitor=photo_witness(g,t)
    # The condition just above the closest angular boundary changes the preferred class.
    normal=normalize(t[h]-t[competitor])
    projection=normalize(g-(g*normal).sum(1)[:,None]*normal)
    torch.testing.assert_close((projection*t[h]).sum(1),(projection*t[competitor]).sum(1))
    torch.testing.assert_close((g*projection).sum(1).clamp(-1,1).acos(),r)
    def solver(b,gram):
        vals,vec=np.linalg.eigh(gram)
        keep=vals>1e-10
        z=np.sqrt(vals[keep])[:,None]*vec[:,keep].T
        rhs=np.linalg.lstsq(z.T,b,rcond=1e-12)[0]
        lam,_=nnls(z,rhs)
        ids=np.flatnonzero(lam>0)
        return ids,lam[ids],b-gram[:,ids]@lam[ids]
    x,_=requested_costs(u,a,h.numpy(),r.numpy(),s.numpy(),solver)
    accept=x[:,h.numpy()]<r.numpy()
    for i in range(len(u)):
        for j in range(len(g)):
            diff=a-a[h[j]]
            lam,_=nnls(diff.T,u[i])
            exact=np.arcsin(np.clip(np.linalg.norm(lam@diff),0,1))
            assert accept[i,j]==(exact<float(r[j]))
    x2,_=requested_costs(u[:2],a,h[[1,1,6]].numpy(),r[[1,1,6]].numpy(),s[[1,1,6]].numpy(),solver)
    np.testing.assert_array_equal(accept[:2,[1,1,6]],x2[:,h[[1,1,6]].numpy()]<r[[1,1,6]].numpy())
