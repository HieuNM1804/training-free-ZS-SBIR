"""Crossed source-balanced diagnostic. No changes to retrieval or evaluator."""
import numpy as np
import torch
from torch.nn.functional import normalize
from . import ref_bilinear as bl
from .head_pairs import io


def draw(gl, src, ids, seed):
    rng = np.random.default_rng(seed)
    labels = gl[ids]
    rows = np.stack([np.flatnonzero(labels == i) for i in range(25)])
    assert rows.shape == (25, 100)
    a, b = np.where(~np.eye(25, dtype=bool))
    s = rng.integers(100, size=(2, len(a), 4096))
    t = (s + rng.integers(1, 100, size=s.shape)) % 100
    i, j = rows[np.stack([a,b])[:,:,None],s]
    m, n = rows[np.stack([a,b])[:,:,None],t]
    order = np.argsort(src,kind='stable')
    lo, hi = [np.searchsorted(src[order],ids,side=v) for v in ('left','right')]
    q, r = [order[rng.integers(lo[w],hi[w])] for w in (i,j)]
    assert np.all(src[q]==ids[i]) and np.all(src[r]==ids[j])
    assert np.all(i!=m) and np.all(j!=n)
    return torch.tensor(np.stack([q,r,m,n]),device='cuda')


def stats(scores, indices):
    q,r,m,n = indices
    x,y,a,b = [scores[i,j].double() for i,j in ((q,m),(r,n),(q,n),(r,m))]
    k=(x+y-a-b)/2
    c=(x+b-a-y)/2
    h=(x+a-b-y)/2
    assert max(float((l-rhs).abs().max()) for l,rhs in (
        (k+c,x-a),(k-c,y-b),(k+h,x-b),(k-h,y-a)))<1e-12
    def win(v): return ((v>0).double()+(v==0).double()/2)
    row=(win(x-a)+win(y-b))/2
    col=(win(x-b)+win(y-a))/2
    fields=[row,col,win(k),row*(k>0),col*(k>0),row*(k<0),col*(k<0),
            k,c.abs(),h.abs(),(k==0).double()]
    return torch.stack([u.mean(1) for u in fields]).cpu().numpy()


@torch.inference_mode()
def run():
    io.setup()
    q,f,slog=bl.messages('sketch')
    m,g,plog=bl.messages('photo')
    _,gl,src=io.labels()
    ids=np.unique(src.numpy())
    assert len(ids)==2500 and len(g)==17100 and len(q)==14179
    indices=[draw(gl.numpy(),src.numpy(),ids,seed) for seed in (42,43)]
    ix=torch.triu_indices(512,512,device='cuda')
    coef=(1+(ix[0]!=ix[1]).float()).sqrt()
    def pack(t): return bl.pack(t,ix,coef,True)
    def global_mat(v):
        z=normalize(bl.signed_root(v))
        return z[:,ix[0]]*z[:,ix[1]]*coef
    px=torch.cat([pack(t) for t in m[ids].split(64)])
    pg=torch.cat([global_mat(t) for t in g[ids].split(64)])
    scores=torch.empty(4,len(q),len(ids),device='cuda')
    err=0.0
    for i in range(0,len(q),64):
        sl=slice(i,i+64)
        sx,sg=pack(q[sl]),global_mat(f[sl])
        scores[:,sl]=torch.stack([sg@pg.T,sx@pg.T,sg@px.T,sx@px.T])
        ref=(normalize(bl.signed_root(f[sl]))@normalize(bl.signed_root(g[ids])).T).square()
        err=max(err,float((ref-scores[0,sl]).abs().max()))
    assert err<1e-5
    out=np.stack([[stats(z,t) for z in scores] for t in indices])
    print('GG XG GX XX',out.mean((0,3))[:,:3],err,flush=True)
    np.savez_compressed(io.OUT/'quartet.npz',out=out,err=err,code=io.sha(__file__),bl=io.sha(bl.__file__),cache=[slog['sha256'],plog['sha256']],gpu=torch.cuda.get_device_name(),seeds=[42,43])


if __name__=='__main__': run()
