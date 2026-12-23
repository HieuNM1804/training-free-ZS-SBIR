"""Transfer of conditional attention displacement, diagnostic only."""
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
    rng=np.random.default_rng(42)
    xy=np.sort(abs(np.indices((7,7)).reshape(2,49)-3),axis=0)
    orbit=xy[0]*4+xy[1];rows=[];counts=[]
    for j in range(0,len(y),128):
        ii=slice(j,j+128);A=old['attention'][ii].cuda().double();P=V[ii].cuda().double()
        assert A.min()>0
        A=A/A.sum(-1,keepdim=True)
        mask=old['edge'][ii].reshape(-1,49).numpy()==0
        counts.append(mask.sum(1));key=orbit+16*mask
        base=key.argsort(axis=1,kind='stable').argsort(axis=1)
        perm=np.take_along_axis((key+rng.random(key.shape)).argsort(axis=1),base,axis=1)
        assert np.array_equal(np.take_along_axis(key,perm,axis=1),key)
        F=torch.as_tensor(mask,device='cuda')[:,None]
        C=A.gather(2,torch.as_tensor(perm,device='cuda')[:,None].expand_as(A))
        mass=(A*(~F)).sum(2,keepdim=True)
        def read(a,m):
            w=a*m;size=m.sum(2,keepdim=True)
            z=w/w.sum(2,keepdim=True).clamp_min(1e-30)-m.double()/size.clamp_min(1)
            return freeze.linear((((z*mass).unsqueeze(3)*P).sum(2)).flatten(1),op)
        rows.append(torch.stack([read(A,F),read(A,~F),read(C,F)],1))
    f,s,b=torch.cat(rows).unbind(1);t=u[I,None]
    X=unit(orth(torch.cat([f[ids],b[I,None]],1),t));Y=unit(orth(s[I,None],t))
    Z=torch.cat([(X*Y).sum(2,keepdim=True),-X@targets[I]],2).cpu().numpy()
    stats=np.stack([Z[c[I].cpu().numpy()==j].sum(0) for j in range(25)])
    np.savez(io.OUT/'flatshift.npz',tot=stats,code=io.sha(__file__),ref=io.sha(io.OUT/'vote.npz'),cache=log['sha256'],hist=np.bincount(np.concatenate(counts),minlength=50));print(Z.mean(0)[:,[0,1,10]])
if __name__=='__main__':run()
