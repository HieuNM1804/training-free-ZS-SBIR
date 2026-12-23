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
    t=normalize(remove(basis,t),dim=1)
    patches=torch.cat([freeze.linear(z.cuda().double().transpose(1,2).flatten(2),op).cpu() for z in V.split(128)])
    mask=old['edge'].numpy()>0;ok=mask.any(1)&~mask.all(1);rng=np.random.default_rng(42)
    xy=np.sort(abs(np.indices((7,7)).reshape(2,49)-3),axis=0);group=xy[0]*4+xy[1]
    res=[];ids=np.flatnonzero(ok)
    for j in range(0,len(ids),128):
        ii=ids[j:j+128];m=mask[ii];n=len(ii);P=patches[ii].cuda();B=basis[ii];T=t[ii,:,1]
        def test(w):
            a=torch.as_tensor(w,device='cuda',dtype=torch.float64);pos=a.sum(2,keepdim=True)
            F=(a/pos-(1-a)/(49-pos))@P
            v=normalize(remove(B,F.transpose(1,2)),dim=1)
            return (v*T[:,:,None]).sum(1).mean(1)
        data=[test(m[:,None])]
        for grp in [np.zeros(49),group]:
            w=np.broadcast_to(m[:,None],(n,32,49)).copy()
            for h in np.unique(grp):
                sel=np.flatnonzero(grp==h);order=rng.random((n,32,len(sel))).argsort(2)
                w[:,:,sel]=np.take_along_axis(m[:,None,sel],order,axis=2)
            assert (w.sum(2)==m.sum(1,keepdims=True)).all()
            data.append(test(w))
        data.append((normalize(remove(B,P.mean(1)[:,:,None]).squeeze(-1))*T).sum(1))
        res.append(torch.stack(data,1).cpu())
    z=torch.cat(res).numpy();print(len(z),z.mean(0))
    np.savez(io.OUT/'ink.npz',x=z,ids=ids,code=io.sha(__file__),ref=io.sha(io.OUT/'span.npz'),cache=log['sha256'])
if __name__=='__main__':run()
