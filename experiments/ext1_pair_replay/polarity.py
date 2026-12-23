"""Within-site cancellation in native and rotated coordinates, diagnostic only."""
import numpy as np,torch
from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze
from .head_pairs import bracket

@torch.inference_mode()
def run():
    io.setup();v,old,op,log=freeze.cached('sketch');gl0,gl,src=io.labels();y=gl[src].cuda();g=gl.cuda()
    partner=freeze.source('photo')[0]['visual'].cuda();P=partner.double();h=np.ones((1,1))
    for _ in range(9):h=np.block([[h,h],[h,-h]])
    q,r=np.linalg.qr(np.random.default_rng(42).normal(size=(512,512)))
    rot=[torch.tensor(x,device='cuda') for x in [np.eye(512),h/np.sqrt(512),q*np.sign(r.diagonal())]]
    for u in rot:assert (u@u.T-rot[0]).abs().max()<1e-10
    galleries=[(P@u).abs().T.contiguous() for u in rot];rows=[];err=0.
    op={k:t.double() for k,t in op.items()}
    for start in range(0,len(v),24):
        sl=slice(start,start+24);w=old['attention'][sl].cuda().double()
        a=freeze.linear((v[sl].cuda().double()*w.unsqueeze(-1)).transpose(1,2).flatten(2),op)
        a=a/a.sum(1).norm(dim=1)[:,None,None];s=old['visual'][sl].cuda()@partner.T
        i,j,l,r,m,gap=bracket(s,y[sl,None]==g);ok=gap<=1e-3
        i,j,l,r,m,gap=[u[ok] for u in (i,j,l,r,m,gap)]
        out=torch.zeros((len(s),2,21),device='cuda',dtype=torch.double)
        if len(i):
            counts=i.bincount(minlength=len(s));width=int(counts.max())
            slot=torch.arange(len(i),device='cuda')-(counts.cumsum(0)-counts)[i]
            pivot=i.new_zeros(len(s),width);metrics=[]
            for partner_id in [j,l,r]:
                pivot[i,slot]=partner_id
                def dot(left,right):return (left@right[pivot].transpose(1,2)).transpose(1,2)[i,slot]
                c=dot(a,P);err=max(err,(c.sum(1)-s[i,partner_id]).abs().max().item());stats=[c.square().sum(1)]
                for u,gal in zip(rot,galleries):
                    d=dot((a@u).abs(),gal.T);positive=(d+c)/2;negative=(d-c)/2
                    stats.extend([(positive*negative).sum(1),positive.square().sum(1),negative.square().sum(1)])
                metrics.append(torch.stack(stats,1))
            p,d,u=metrics;diff=p-(d+(u-d)*m[:,None]);win=(diff.sign()+1)/2
            vals=torch.cat([torch.ones_like(m[:,None]),diff,win],1)
            out[:,0].index_add_(0,i,vals);out[:,1].index_add_(0,i,vals*(gap<=1e-4)[:,None])
        rows.append(out.cpu())
        if start%4096==0:print(start,err,flush=True)
    x=torch.cat(rows).numpy();print(x.sum(0)[:,:7],flush=True);
    assert err<1e-5
    np.savez_compressed(io.OUT/'polarity.npz',sketch=x,code=io.sha(__file__),ref=io.sha(io.OUT/'head_pairs.npz'),cache=[log['sha256']],err=err,gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
