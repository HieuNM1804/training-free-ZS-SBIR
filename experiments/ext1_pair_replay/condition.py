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
    D=[]
    for k in [0,1]:
        v=G[half==k];z=gl[half==k];delta=normalize(torch.stack([v[z==j].mean(0)-v[z!=j].mean(0) for j in range(25)]))[c];a=[]
        for i in range(0,len(y),64):
            ii=slice(i,i+64);order=(y[ii]@v.T).argsort(dim=1,descending=True,stable=True)
            same=z[order]==c[ii,None];w=same.double()/torch.arange(1,len(v)+1,device=y.device)
            q=w*(~same).cumsum(1)-(~same)*w.flip(1).cumsum(1).flip(1)
            a.append(torch.zeros_like(q).scatter_(1,order,q)@v)
        t=torch.cat(a);u=normalize(y);v=normalize(drop(delta,u));q=drop(t,u);e=normalize(drop(q,v))
        assert (e*u).sum(1).abs().max()<1e-9 and (e*delta).sum(1).abs().max()<1e-9
        D.append(torch.stack([normalize(t),normalize(drop(t,delta)),normalize(q),e],1))
    ids=np.load(io.OUT/'span.npz')['indices'];I=ids[:,0];T=sum((D[h][I,None]*D[1-h][ids]).sum(-1) for h in (0,1))*.5
    data=T.cpu().numpy();stats=np.stack([data[c[I].cpu().numpy()==j].sum(0) for j in range(25)])
    np.savez(io.OUT/'condition.npz',tot=stats,code=io.sha(__file__),ref=io.sha(io.OUT/'span.npz'),half=half.astype(np.uint8));print(data.mean(0))
if __name__=='__main__':run()
