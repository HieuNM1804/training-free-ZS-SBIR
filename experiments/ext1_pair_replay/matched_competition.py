"""Check class transfer, diagnostics only. No model reruns or input edits."""
import numpy as np,torch
from torch.nn.functional import normalize
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze, score

@torch.inference_mode()
def run():
    io.setup();V,Q,op,log=freeze.cached('sketch');G=freeze.source('photo')[0]['visual'].cuda()
    _,gl,src=io.labels();lab=gl[src];L=gl.cuda();rows=[];err=0.
    y=lab.cuda();masks=[];lab_np=gl.numpy();sizes=[]
    for seed in (42,43,44):
        rng=np.random.default_rng(seed);split=np.zeros((25,25),bool)
        for k in range(25):split[k,rng.choice(np.flatnonzero(np.arange(25)!=k),12,replace=False)]=True
        if seed==42:assert np.array_equal(split,np.load(io.OUT/'competition.npz')['split'])
        a=split[:,lab_np];b=np.zeros_like(a)
        for k in range(25):b[k,rng.choice(np.flatnonzero(lab_np!=k),a[k].sum(),replace=False)]=True
        assert (a.sum(1)==b.sum(1)).all() and not ((a|b)&(lab_np==np.arange(25)[:,None])).any()
        sizes.append(a.sum(1));masks.extend([torch.as_tensor(f,device='cuda') for f in (a,b)])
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
        label=y[sl].repeat_interleave(50)[:,None];classes=L[order];same=classes==label
        p=same.float();num=p.cumsum(1);counts=p.sum(1);stats=[]
        for mask in masks:
            part=mask[label,order]
            def calc(s):
                den=(s|same).cumsum(1,dtype=torch.float32).clamp_min(1)
                return ((p*(num/den)).sum(1)/counts).view(-1,50)
            u,v=calc(part),calc(~part);a,ia=u.max(1);b,ib=v.max(1)
            best=(a+b)*.5
            transfer=(u.gather(1,ib[:,None])+v.gather(1,ia[:,None])).flatten()*.5
            stats.append(torch.stack([best-transfer,best-((u+v)*.5).amax(1),best-(u[:,0]+v[:,0])*.5],1))
        rows.append(torch.stack(stats,1).cpu())
        if i%4096==0:print(i,err,flush=True)
    assert err<1e-5
    z=torch.cat(rows).numpy();print(z.mean(0))
    np.savez_compressed(io.OUT/'matched_competition.npz',x=z,code=io.sha(__file__),ref=io.sha(io.OUT/'competition.npz'),cache=log['sha256'],err=err,gpu=torch.cuda.get_device_name(),sizes=np.stack(sizes))
if __name__=='__main__':run()
