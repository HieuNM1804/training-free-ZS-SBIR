"""Class directions in the patch tangent after removing the two global readouts."""
import numpy as np,torch
from torch.nn.functional import normalize
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze

@torch.inference_mode()
def run():
    io.setup();ref=np.load(io.OUT/'readgate.npz');q,g=[io.META/f'kv-{k}.pt' for k in ('sketch','photo')]
    assert list(ref['cache'])==[io.sha(q),io.sha(g)]
    Q,G=[torch.load(f,map_location='cuda',weights_only=True) for f in (q,g)]
    V,old,op,log=freeze.cached('sketch');op={k:v.double() for k,v in op.items()}
    _,gl,src=io.labels();gl=gl.cuda();s=src.cuda();c=gl[s];x=Q['10'].double();y=Q['11'].double();gallery=G['11'].double()
    def grouped(t,l):
        return t.new_zeros((int(l.max())+1,t.size(1))).index_add_(0,l,t)
    def mean(t):return t[:,:-1]/t[:,[-1]]
    def target(v,l,excluded):
        return normalize(mean(grouped(v,l)[c]-excluded)-mean(v.sum(0)-excluded))
    a=torch.cat([x,torch.ones_like(x[:,:1])],1);b=torch.cat([gallery,torch.ones_like(gallery[:,:1])],1)
    t=torch.stack([target(a,c,grouped(a,s)[s]),target(b,gl,b[s])],2)
    u=normalize(x);v=normalize(y-(u*y).sum(1,keepdim=True)*u);basis=torch.stack([u,v],2)
    def remove(B,z):return z-B@(B.transpose(-1,-2)@z)
    unif=torch.cat([freeze.linear(z.cuda().double().mean(2).flatten(1),op) for z in V.split(256)])
    ids=np.load(io.OUT/'span.npz')['indices'];data=[];allcorr=[]
    for i in range(0,len(y),64):
        ii=slice(i,i+64)
        order=(y[ii]@gallery.T).argsort(dim=1,descending=True,stable=True)
        same=gl[order]==c[ii,None];w=same.double()/torch.arange(1,len(gl)+1,device=x.device)
        q=w*(~same).cumsum(1)-(~same)*w.flip(1).cumsum(1).flip(1)
        assert q.sum(1).abs().max()<1.e-8
        corr=torch.zeros_like(q).scatter_(1,order,q)@gallery
        allcorr.append(corr)
    D=torch.cat(allcorr)
    for i in range(0,len(ids),128):
        a=ids[i:i+128];ii=a[:,0];T=D[a].transpose(1,2);rows=[]
        U=torch.stack([unif[ii],D[ii],unif[a[:,1]]],2)
        for B in [basis[ii]*0,y[ii,:,None],basis[ii]]:
            L=normalize(remove(B,U),dim=1);R=normalize(remove(B,T),dim=1)
            rows.append(L.transpose(1,2)@R)
        data.append(torch.stack(rows,1).cpu())
    z=torch.cat(data).numpy();print(z.mean(0))
    np.savez_compressed(io.OUT/'selection.npz',x=z,code=io.sha(__file__),ref=io.sha(io.OUT/'uniform.npz'),cache=log['sha256'])
if __name__=='__main__':run()
