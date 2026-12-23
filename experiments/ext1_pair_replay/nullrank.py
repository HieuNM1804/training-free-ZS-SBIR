import numpy as np, torch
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
        D.append(torch.stack([unit(q),unit(e)],2))
    ids=np.load(io.OUT/'span.npz')['indices'];I=ids[:,0];results=[]
    for idx in range(11):
        U=[V[idx] if idx<10 else unit(orth(V[0],V[-1])) for V in D]
        T=sum((U[h][I,None]*U[1-h][ids]).sum(-1) for h in (0,1))*.5
        data=T.cpu().numpy();results.append(np.stack([data[c[I].cpu().numpy()==j].sum(0) for j in range(25)]))
    S=np.stack(results);prev=np.load(io.OUT/'condition.npz')['tot'][:,:,2:]
    np.testing.assert_allclose(S[0],prev,atol=1e-7,rtol=0)
    print(S.sum(1)[:,:,-1]/len(I))
    np.savez(io.OUT/'nullrank.npz',tot=S,code=io.sha(__file__),ref=io.sha(io.OUT/'condition.npz'),half=half.astype(np.uint8))
if __name__=='__main__':run()
