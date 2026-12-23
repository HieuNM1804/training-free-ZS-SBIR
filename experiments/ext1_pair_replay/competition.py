"""Check class transfer, diagnostics only. No model reruns or input edits."""
import numpy as np,torch
from torch.nn.functional import normalize
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze, score

@torch.inference_mode()
def run():
    io.setup();V,Q,op,log=freeze.cached('sketch');G=freeze.source('photo')[0]['visual'].cuda()
    _,gl,src=io.labels();lab=gl[src];L=gl.cuda();rows=[];err=0.
    half=np.load(io.OUT/'halves.npz')['half'];H=torch.as_tensor(half,device='cuda')
    rng=np.random.default_rng(42);split=np.zeros((25,25),bool)
    for k in range(25):split[k,rng.choice(np.flatnonzero(np.arange(25)!=k),12,replace=False)]=True
    split=torch.as_tensor(split,device='cuda');y=lab.cuda();idx=src.cuda();Y=Q['visual'].cuda()
    def totals(z,features):
        val=torch.cat([features,torch.ones_like(features[:,:1])],1).double()
        return val.new_zeros(int(z.max())+1,val.size(1)).index_add_(0,z,val)
    def avg(group):return group[:,:-1]/group[:,[-1]]
    tags=totals(y,Y);byid=totals(idx,Y);photo=totals(L,G)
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
        group=split[label,classes];h=H[order].bool();p=same.float();num=p.cumsum(1);counts=p.sum(1)
        stats=[]
        for part in (group,~group,h,~h):
            ap=(p*(num/(part|same).cumsum(1,dtype=torch.float32).clamp_min(1))).sum(1)/counts
            stats.append(ap.view(-1,50))
        assert torch.equal(L[idx[sl]],y[sl]);pos=photo[y[sl]].clone();pos[:,:-1]-=G[idx[sl]];pos[:,-1]-=1
        mu=avg(pos);neg=avg(photo.sum(0)-photo[y[sl]])
        sk=avg(tags[y[sl]]-byid[idx[sl]])-avg(tags.sum(0)-tags[y[sl]])
        targets=torch.stack([mu,mu-neg,sk],2)
        picks=(t.double()@targets).argmax(1)
        rows.append((torch.stack(stats,2).cpu(),picks.cpu()))
        if i%4096==0:print(i,err,flush=True)
    assert err<1e-5
    z,idx=[torch.cat(v).numpy() for v in zip(*rows)];print(z[:,0].mean(0))
    np.savez_compressed(io.OUT/'competition.npz',x=z,idx=idx,code=io.sha(__file__),ref=io.sha(io.OUT/'omit.npz'),cache=log['sha256'],err=err,gpu=torch.cuda.get_device_name(),split=split.cpu().numpy())
if __name__=='__main__':run()
