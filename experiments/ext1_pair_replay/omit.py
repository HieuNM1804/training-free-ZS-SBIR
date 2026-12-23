"""Single-address deletion oracle, diagnostics only. No model reruns or input edits."""
import numpy as np,torch
from torch.nn.functional import normalize
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze, score

@torch.inference_mode()
def run():
    io.setup();V,Q,op,log=freeze.cached('sketch');G=freeze.source('photo')[0]['visual'].cuda()
    _,gl,src=io.labels();lab=gl[src];L=gl.cuda();rows=[];err=0.
    half=np.load(io.OUT/'halves.npz')['half'];H=torch.as_tensor(half,device='cuda')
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
        scores=t.flatten(0,1)@G.T
        order=scores.argsort(dim=1,descending=True,stable=True)
        same=L[order]==lab[sl].cuda().repeat_interleave(50)[:,None]
        h=H[order];stats=[]
        for keep in (torch.ones_like(h,dtype=torch.bool),h==0,h==1):
            p=(keep&same).float()
            ap=(p*(p.cumsum(1)/keep.cumsum(1,dtype=torch.float32).clamp_min(1))).sum(1)/p.sum(1)
            stats.append(ap.view(-1,50))
        if i%4096==0:
            vref=scores[:50].cpu();yref=lab[i].expand(50)
            check=score.metrics.evaluate_batch(list(zip(vref,yref,strict=True)),gl,0,100)
            torch.testing.assert_close(stats[0][0].cpu(),check[:,0],rtol=0,atol=2e-5)
            print(i,err,flush=True)
        rows.append(torch.stack(stats+[(t-q[:,None]).square().sum(2)],2).cpu())
    assert err<1e-5
    z=torch.cat(rows).numpy();print(z[:,0,0].mean(),z[:,:,0].max(1).mean())
    np.savez_compressed(io.OUT/'omit.npz',x=z,flat=(Q['edge']==0).numpy(),code=io.sha(__file__),ref=io.sha(io.OUT/'halves.npz'),cache=log['sha256'],err=err,gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
