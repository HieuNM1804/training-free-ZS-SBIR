import numpy as np, torch
from experiments.ext1_visual_error_audit.mvp import freeze
from torch.nn.functional import normalize
from experiments.ext1_visual_error_audit import capture as io
@torch.inference_mode()
def run():
    io.setup();ref=np.load(io.OUT/'readgate.npz');q,g=[io.META/f'kv-{k}.pt' for k in ('sketch','photo')]
    assert list(ref['cache'])==[io.sha(q),io.sha(g)]
    y,G=[torch.load(f,map_location='cuda',weights_only=True)['11'].double() for f in (q,g)]
    _,gl,src=io.labels();gl=gl.cuda();c=gl[src.cuda()];rng=np.random.default_rng(42);lab=gl.cpu().numpy();half=np.zeros(len(lab),int)
    for j in range(25):half[rng.permutation(np.flatnonzero(lab==j))[::2]]=1
    assert np.array_equal(half,np.load(io.OUT/'halves.npz')['half'])
    def drop(a,b):return a-(a*b).sum(1,keepdim=True)*b
    def unit(t):return normalize(t,dim=-1)
    def orth(t,b):return t-(t*b).sum(-1,keepdim=True)*b
    D=[];rng=np.random.default_rng(42)
    for k in [0,1]:
        v=G[half==k];z=gl[half==k];delta=normalize(torch.stack([v[z==j].mean(0)-v[z!=j].mean(0) for j in range(25)]))[c];a=[]
        r=torch.arange(1,len(v)+1,device=y.device,dtype=torch.float64)
        base=1-(1/r).flip(0).cumsum(0).flip(0);assert base.sum().abs()<1e-7
        L=torch.stack([z]+[z[rng.permutation(len(v))] for _ in range(8)])
        for i in range(0,len(y),64):
            ii=slice(i,i+64);order=(y[ii]@v.T).argsort(dim=1,descending=True,stable=True)
            same=L[:,order]==c[None,ii,None];w=same.double()/r
            q=w*(~same).cumsum(2)-(~same)*w.flip(2).cumsum(2).flip(2)
            q=torch.cat([q,base.expand(1,len(order),-1)])
            a.append(torch.zeros_like(q).scatter_(2,order[None].expand_as(q),q)@v)
        t=torch.cat(a,1);u=normalize(y);b=normalize(drop(delta,u));q=orth(t,u);e=orth(q,b)
        D.append(unit(orth(e[:-1],unit(e[-1]))))
    ids=np.load(io.OUT/'span.npz')['indices'];I=ids[:,0]
    targets=torch.cat(D).permute(1,2,0);del D,t,q,e
    V,old,op,log=freeze.cached('sketch');op={k:t.double() for k,t in op.items()}
    derivatives=[]
    for j in range(0,len(y),128):
        sl=slice(j,j+128);A=old['attention'][sl].cuda().double();P=V[sl].cuda().double()
        A=A/A.sum(-1,keepdim=True);mu=(A[:,:,:,None]*P).sum(2,keepdim=True)
        H=(A[:,:,:,None]*(P-mu)).transpose(1,2).flatten(2);M=freeze.linear(H,op)
        assert M.sum(1).abs().max()<1e-8
        derivatives.append(M[:,:48].contiguous().cpu())
    J=torch.cat(derivatives);out=[];minimum=1e9
    for j in range(0,len(ids),64):
        ii=ids[j:j+64];A=J[ii].cuda();B=u[ii[:,0],None,None]
        L=unit(orth(A,B));gram=L@L.transpose(-1,-2);rhs=L@targets[ii[:,0],None]
        C=torch.linalg.cholesky(gram.cpu());minimum=min(minimum,C.diagonal(dim1=-2,dim2=-1).min().item())
        scores=torch.linalg.solve_triangular(C,rhs.cpu(),upper=False).square().sum(2)
        out.append(scores.reshape(len(ii),4,2,9))
    data=torch.cat(out).numpy();assert np.isfinite(data).all() and data.max()<1.00001
    stats=np.stack([data[c[I].cpu().numpy()==j].sum(0) for j in range(25)])
    np.savez(io.OUT/'tangent.npz',tot=stats,code=io.sha(__file__),ref=io.sha(io.OUT/'nullrank.npz'),cache=log['sha256'],minimum=minimum)
    print(data.mean((0,2)),minimum)
if __name__=='__main__':run()
