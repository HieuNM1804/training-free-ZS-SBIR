"""Check class transfer, diagnostics only. No model reruns or input edits."""
import numpy as np,torch
from torch.nn.functional import normalize
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze, score

@torch.inference_mode()
def run():
    io.setup();V,Q,op,log=freeze.cached('sketch');G=freeze.source('photo')[0]['visual'].cuda()
    _,gl,src=io.labels();lab=gl[src];L=gl.cuda();rows=[];err=0.
    idx=src.cuda();y=lab.cuda();sources=idx.unique();tags=L[sources];gallery=G.double();P=gallery[sources]
    half=torch.as_tensor(np.load(io.OUT/'halves.npz')['half'],device='cuda')[sources]
    ap=torch.as_tensor(np.load(io.OUT/'omit.npz')['x'][:,:,:3],device='cuda')
    rng=np.random.default_rng(42);Y=Q['visual'].double();r=src.numpy();m=[np.flatnonzero(r==k) for k in sources.cpu().numpy()]
    S=torch.stack([Y[g].mean(0) for g in m]).cuda();U=Y[[rng.choice(g) for g in m]].cuda()
    T=torch.cat([P,S,U],1);assert P.size(0)==2500
    for i in range(0,len(V),32):
        sl=slice(i,i+32);a=Q['attention'][sl].cuda().double();v=V[sl].cuda().double()
        a=a/a.sum(-1,keepdim=True);assert a.max()<1
        x=(a.unsqueeze(-1)*v).sum(2,keepdim=True)
        z=x+(x-v)*(a/(1-a)).unsqueeze(-1)
        if i==0:
            for k in [0,24,48]:
                b=a.clone();b[:,:,k]=0;b/=b.sum(2,keepdim=True)
                torch.testing.assert_close(z[:,:,k],(b.unsqueeze(-1)*v).sum(2),rtol=1e-8,atol=1e-9)
        w=torch.cat([x,z],2).transpose(1,2).flatten(2)
        t=normalize(freeze.linear(w.float(),op),dim=2);q=Q['visual'][sl].cuda()
        err=max(err,(t[:,0]-q).abs().max().item());t[:,0]=q
        stats=[]
        for keep,col in [(half==0,2),(half==1,1)]:
            pos=(y[sl,None]==tags)&(idx[sl,None]!=sources)&keep;neg=(y[sl,None]!=tags)&keep
            def center(b):
                assert b.any(1).all()
                return ((b.double()@T)/b.sum(1,keepdim=True)).chunk(3,1)
            pp,ps,pu=center(pos);np_,ns,nu=center(neg)
            targets=torch.stack([pp-np_,ps-ns,pu-nu,pp,ps,ps+np_-ns],2)
            choice=(t.double()@targets[:,:,:3]).argmax(1)
            cand=t[torch.arange(len(t),device='cuda')[:,None],choice].double()
            valid=(idx[sl,None]!=sources[~keep]);correct=y[sl,None]==tags[~keep]
            def evaluate(features):
                order=(cand@features[~keep].T).argsort(dim=-1,descending=True,stable=True)
                ok=valid[:,None].expand_as(order).gather(2,order)
                pos=(correct[:,None].expand_as(order).gather(2,order)&ok).double()
                return (pos*pos.cumsum(2)/ok.cumsum(2).clamp_min(1)).sum(2)/pos.sum(2)
            scores=[evaluate(z) for z in (P,normalize(S),U)]
            stats.append(torch.stack(scores+[ap[sl,:,col].gather(1,choice)],1))
        rows.append(torch.stack(stats,1).cpu())
    assert err<1e-5
    z=torch.cat(rows).numpy();print(z.mean(0,dtype=float))
    np.savez_compressed(io.OUT/'domain_swap.npz',x=z,code=io.sha(__file__),ref=io.sha(io.OUT/'paired_choice.npz'),cache=log['sha256'],err=err,gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
