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

    rng=np.random.default_rng(42);lab=c.cpu().numpy();ids=src.cpu().numpy();indices=[]
    for cl in range(25):
        different=np.flatnonzero(lab!=cl);group=np.flatnonzero(lab==cl)
        for h in np.unique(ids[group]):
            here=group[ids[group]==h];other=group[ids[group]!=h]
            if len(here)<2:continue
            for i in here:indices.append([i,rng.choice(different),rng.choice(other),rng.choice(here[here!=i])])
    indices=np.array(indices);out=[];diag=[]
    i,k=indices[:,0],indices[:,2];hs=s[k];ea=grouped(a,s)[s];eb=b[s]
    ea[i]+=ea[k].clone();eb[i]+=eb[k].clone()
    t=torch.stack([target(a,c,ea),target(b,gl,eb)],2)
    patches=torch.cat([freeze.linear(z.cuda().double().transpose(1,2).flatten(2),op).cpu() for z in V.split(128)])
    for j in range(0,len(indices),128):
        ii=indices[j:j+128];p=patches[ii].cuda();X=(p[:,:,1:]-p[:,:,:1]).transpose(2,3)
        i=ii[:,0];k=ii[:,2];hs=s[k]
        X0=X;local=[]
        for refidx in [-1,0,2,3]:
            B=basis[ii[:,refidx]][:,None] if refidx>=0 else basis[i,None]*0
            X=remove(B,X0)
            T=normalize(remove(B[:,0],t[i]),dim=1)
            gram=X.transpose(2,3)@X;rhs=X.transpose(2,3)@T[:,None]
            L=torch.linalg.cholesky(gram.cpu());diag.append(L.diagonal(dim1=-2,dim2=-1).min().item())
            local.append(torch.linalg.solve_triangular(L,rhs.cpu(),upper=False).square().sum(2))
        out.append(torch.stack(local,1))
    x=torch.cat(out).numpy();print(x.mean(0),min(diag),x.shape)
    assert x.max()<1.000001 and x.min()>=0
    np.savez_compressed(io.OUT/'plane.npz',x=x,indices=indices,code=io.sha(__file__),cache=log['sha256'],ref=io.sha(io.OUT/'readgate.npz'),minimum=min(diag),freeze=io.sha(freeze.__file__))
if __name__=='__main__':run()
