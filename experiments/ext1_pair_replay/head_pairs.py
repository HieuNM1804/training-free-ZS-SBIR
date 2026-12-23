"""Diagnostic only. Contrast co-located cross-head terms at matched cosine."""
import numpy as np
import torch
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze

def bracket(s,truth):
    # Keep all rows. Locate surrounding non-matches in the wrong-class list.
    v,k=s.masked_fill(truth,torch.inf).sort(dim=1,stable=True)
    i,j=torch.where(truth);q=s[i,j].double()
    r=torch.searchsorted(v,s.contiguous())[i,j].clamp_max(s.size(1)-1)
    h=v[i,r].double();l=torch.where(q==h,r,r-1);ok=(l>=0)&h.isfinite()
    i,j,l,r,q,h=[t[ok] for t in (i,j,l,r,q,h)]
    b=v[i,l].double();w=(q-b)/(h-b).clamp_min(1e-30)
    assert (w>=0).all() and (w<=1).all() and (q-b-w*(h-b)).abs().max()<1e-9
    return i,j,k[i,l],k[i,r],w,torch.maximum(q-b,h-q)

def measure(z,bins):
    # z: matched pairs x 12 x 49, already scaled by query norm.
    t=z.sum(1).square().sum(1);d=z.square().sum((1,2));x=t-d
    a=z@bins;o=a.sum(1).square().sum(1)-a.square().sum((1,2))
    oppose=2*(z.clamp_min(0).sum(1)*(-z).clamp_min(0).sum(1)).sum(1)
    return torch.stack([t,d,x,o,x-o,oppose],1)

@torch.inference_mode()
def run():
    io.setup();_,gl,src=io.labels();labels=[gl[src].cuda(),gl.cuda()]
    xy=np.sort(abs(np.indices((7,7)).reshape(2,49)-3),axis=0)
    orbit=np.unique(xy[0]*4+xy[1],return_inverse=True)[1]
    masks=torch.as_tensor(np.eye(10)[orbit],device='cuda',dtype=torch.double)
    bins=masks/masks.sum(0).sqrt();result=[];hashes=[];err=0.
    for side,role in enumerate(['sketch','photo']):
        v,old,op,log=freeze.cached(role);hashes.append(log['sha256'])
        partner=freeze.source(['photo','sketch'][side])[0]['visual'].cuda()
        B=freeze.linear(torch.eye(768,dtype=torch.double,device='cuda'),{k:t.double() for k,t in op.items()})
        right=(partner.double()@B.T).view(-1,12,64);rows=[]
        for start in range(0,len(v),32):
            sl=slice(start,start+32);vals=v[sl].cuda().double();w=old['attention'][sl].cuda().double()
            z=vals*w.unsqueeze(3);raw=z.sum(2).flatten(1)@B
            z=z/raw.norm(dim=1)[:,None,None,None]
            s=old['visual'][sl].cuda()@partner.T
            same=labels[side][sl,None]==labels[1-side]
            i,j,l,r,m,gap=bracket(s,same);ok=gap<=1e-3
            i,j,l,r,m,gap=[u[ok] for u in (i,j,l,r,m,gap)]
            out=torch.zeros((len(s),2,13),device='cuda',dtype=torch.double)
            if len(i):
                counts=i.bincount(minlength=len(s));width=int(counts.max())
                slot=torch.arange(len(i),device='cuda')-(counts.cumsum(0)-counts)[i]
                pivot=i.new_zeros(len(s),width);metrics=[]
                for partner_id in [j,l,r]:
                    pivot[i,slot]=partner_id
                    val=z@right[pivot].permute(0,2,3,1)
                    y=val.permute(0,3,1,2)[i,slot]
                    err=max(err,(y.sum((1,2))-s[i,partner_id]).abs().max().item())
                    metrics.append(measure(y,bins))
                p,d,u=metrics;diff=p-(d+(u-d)*m[:,None]);win=(diff.sign()+1)/2
                vals=torch.cat([torch.ones_like(m[:,None]),diff,win],1)
                out[:,0].index_add_(0,i,vals);out[:,1].index_add_(0,i,vals*(gap<=1e-4)[:,None])
            rows.append(out.cpu())
            if start%4096==0:print(role,start,err,flush=True)
        x=torch.cat(rows).numpy();print(x.sum(0)[:,:7],flush=True);result.append(x)
    assert err<1e-5
    np.savez_compressed(io.OUT/'head_pairs.npz',sketch=result[0],photo=result[1],code=io.sha(__file__),ref=io.sha(io.OUT/'domain_swap.npz'),cache=hashes,err=err,gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
