"""Label-assisted exact ranking interval for a fixed set of scores. No retrieval output."""
from . import native_support as ns
from .radial import io,torch,np

def cached():
    ref=np.load(io.OUT/'native_support.npz');path=io.META/'native18.pt'
    assert ref['cache']==io.sha(path) and ref['code']==io.sha(ns.__file__)
    data=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    assert data['code']==ref['code'] and data['ck']==io.visual.CHECKPOINT_SHA
    return ref,data

def bounds(v,truth):
    t=((v+1)*.5).clamp(min=torch.finfo(v.dtype).eps,max=1.).contiguous()
    assert t.dtype==torch.float32 and t.min()>=.5 and t.max()<=1.
    # Exact lexicographic ordering because all floats are positive.
    base=t.view(torch.int32)*2
    den=torch.arange(1,t.shape[1]+1,device=t.device,dtype=torch.double)
    def ap(pos):
        order=(base+pos.int()).argsort(1,descending=True)
        ok=truth.gather(1,order)
        return ((ok.cumsum(1)/den)*ok).sum(1)/ok.sum(1)
    return torch.stack((ap(~truth),ap(truth)),1)

@torch.inference_mode()
def run():
    io.setup();ref,data=cached();g=torch.as_tensor(ref['g'],device='cuda');y=g[ref['s']]
    results={}
    for key in ('W','N'):
        T=data[key].cuda()
        Q=ns.describe(data['q'].cuda(),T[0])[0];G=ns.describe(data['g'].cuda(),T[1])[0]
        out=[]
        for l in range(0,len(Q),64):
            score=Q[l:l+64]@G.T
            out.append(bounds(score,y[l:l+len(score),None]==g))
        x=torch.cat(out).cpu().numpy();a=ref[key][:,0]
        print(key,x.mean(0),a.mean(dtype=float),flush=True)
        assert (x[:,0]<=a+4e-7).all() and (x[:,1]>=a-4e-7).all()
        results[key]=x
        del Q,G
    np.savez_compressed(io.OUT/'native_ties.npz',**results,ref=io.sha(io.OUT/'native_support.npz'),code=io.sha(__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
