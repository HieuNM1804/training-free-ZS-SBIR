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
    ap=torch.as_tensor(np.load(io.OUT/'omit.npz')['x'][:,:,0],device='cuda').double()
    neg=torch.stack([gallery[L!=k].mean(0) for k in range(25)])
    assert len(sources)==2500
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
        loc=idx[sl,None]==sources;alternate=(y[sl,None]==tags)&~loc;wrong=y[sl,None]!=tags
        def mean(u,m):return (u*m).sum(1)/m.sum(1)
        center=alternate.double()@P/alternate.sum(1,keepdim=True)
        raw=t.double()@P.T;stats=[]
        for anchor in (torch.zeros_like(center),neg[y[sl]]):
            choice=(raw-t.double()@anchor[:,:,None]).argmax(1)
            gains=ap[sl].gather(1,choice)
            pick=(t.double()@(center-anchor)[:,:,None]).argmax(1)
            stats.append(torch.stack([mean(gains,m) for m in (loc,alternate,wrong)]+[ap[sl].gather(1,pick)[:,0]],1))
        rows.append(torch.stack(stats,1).cpu())
    assert err<1e-5
    z=torch.cat(rows).numpy();print(z.mean(0))
    np.savez_compressed(io.OUT/'source_choice.npz',x=z,code=io.sha(__file__),ref=io.sha(io.OUT/'omit.npz'),cache=log['sha256'],err=err,gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
