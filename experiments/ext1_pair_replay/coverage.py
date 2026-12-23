"""Coverage of conditional analyses. Only the two existing Ext-1 baselines."""
import torch,numpy as np
from torch.nn.functional import normalize

def lost(s,same,source):
    # Effective similarities include the same floating-point ties as KD.
    keys=((s+1)*.5).clamp(min=torch.finfo(s.dtype).eps,max=1.)
    vals,idx=keys.topk(s.shape[1],dim=1)
    order=same.gather(1,idx);i,t=order.nonzero(as_tuple=True)
    pos=order.cumsum(1)[i,t].double();r=t.double()+1;P=same.sum(1)[i].double();neg=r-pos
    cost=neg/(P*r)
    def total(x):return s.new_zeros(len(s),dtype=torch.double).index_add_(0,i,x)
    assert (total(cost)+total(pos/(P*r))-1).abs().max()<1e-10
    cols=[]
    # Original untransformed bracket used in channel.py.
    vv=s.masked_fill(same,torch.inf).sort(dim=1).values
    j=idx[i,t];raw=s[i,j].double();k=torch.searchsorted(vv,s.contiguous())[i,j]
    hi=vv[i,k].double();l=torch.where(hi==raw,k,k-1)
    gap=torch.maximum(hi-raw,raw-vv[i,l.clamp_min(0)].double())
    good=(l>=0)&(j!=source[i]);shift=2*keys.double()-1
    negkey=shift.masked_fill(same,torch.inf).sort(dim=1).values
    nneg=(~same).sum(1)
    for e in (.001,.0001):
        keep=good&(gap<=e)
        # All negatives strictly above positive + e remain ahead.
        far=nneg[i]-torch.searchsorted(negkey,shift+e,right=True)[i,j]
        near=neg-far;assert (near>=0).all()
        gain=total(pos/P*(1/(r-near)-1/r))
        oracle=shift+same*torch.tensor(e,dtype=torch.double)
        match=same.gather(1,oracle.argsort(dim=1,descending=True,stable=True))
        a,b=torch.where(match);replay=match.cumsum(1)[a,b].double()/(b+1)
        oracle_ap=total(replay/P)
        assert (oracle_ap-1+total(cost)-gain).abs().max()<1e-10
        cols.append(torch.stack((total(cost),total(keep.double()),total(cost*keep),total(near/(P*r)),gain),1))
    return torch.stack(cols,1)

@torch.inference_mode()
def run():
    from .head_pairs import io,freeze
    from . import ref_bilinear as bl
    io.setup();m,f,log=bl.messages('sketch');g=freeze.source('photo')[0]['visual'].cuda();p=normalize(bl.signed_root(g))
    _,gl,src=io.labels();y=gl[src];assert len(y)==14179 and len(gl)==17100
    parts=[]
    for i in range(0,len(src),64):
        sl=slice(i,i+64);t=m[sl];a=normalize(bl.signed_root(t.transpose(1,2)@t).flatten(1)).view(-1,512,512)
        full=torch.cat([((a@r.T)*r.T).sum(1) for r in p.split(1024)],1)
        scores=[(f[sl]@g.T).cpu(),full.cpu()];same=y[sl,None]==gl
        parts.append(torch.stack([lost(s,same,src[sl]) for s in scores],1))
        if i%4096==0:print(i,flush=True)
    x=torch.cat(parts).numpy();print(x.mean(0))
    np.savez_compressed(io.OUT/'coverage.npz',x=x,cache=log['sha256'],code=io.sha(__file__),bl=io.sha(bl.__file__),ref=io.sha(io.OUT/'channel.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
