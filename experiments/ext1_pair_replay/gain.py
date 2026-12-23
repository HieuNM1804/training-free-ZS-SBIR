"""AP-weighted margin diagnostic. No model gradients or new rankings."""
import numpy as np,torch
from .head_pairs import io,freeze
from torch.nn.functional import normalize

def mass(s,y,g):
    idx=((s.cpu()+1)*.5).clamp(torch.finfo(s.dtype).eps,1).topk(len(g),dim=1).indices
    z=g[idx]==y[:,None];r=torch.arange(1,len(g)+1,dtype=torch.double)
    w=z/(z.sum(1,keepdim=True)*r);pos=w*(r-z.cumsum(1))
    neg=w.flip(1).cumsum(1).flip(1)*(~z)
    loss=pos.sum(1);assert (loss-neg.sum(1)).abs().max()<1e-10
    t=torch.zeros_like(pos).scatter_(1,idx,pos-neg)
    if not hasattr(mass,'checked'):
        # Sum over every inversion for the first row, independent of prefix sums.
        good=torch.where(z[0])[0];bad=torch.where(~z[0])[0]
        a,b=torch.where(good[:,None]>bad);check=torch.zeros(len(g),dtype=torch.double)
        v=1/((good[a]+1).double()*len(good))
        check.index_add_(0,idx[0,good[a]],v);check.index_add_(0,idx[0,bad[b]],-v)
        assert (check-t[0]).abs().max()<1e-10;mass.checked=True
    return (t/loss.clamp_min(1e-16)[:,None]).cuda(),loss

def tangent(z,d):
    return z*(d-(z.square()*d).sum(1,keepdim=True))

@torch.inference_mode()
def run():
    io.setup();_,sk,op,log=freeze.cached('sketch');photo=freeze.source('photo')[0]['visual'].cuda();q=sk['visual'].cuda()
    _,gl,src=io.labels();y=gl[src];h=np.ones((1,1))
    for _ in range(9):h=np.block([[h,h],[h,-h]])
    u,r=np.linalg.qr(np.random.default_rng(42).normal(size=(512,512)))
    proj=op['proj'].double();B=freeze.linear(torch.eye(768,device='cuda',dtype=torch.double),{k:v.double() for k,v in op.items()})
    parts=[];errs=[]
    for U in (np.eye(512),h/np.sqrt(512),u*np.sign(r.diagonal())):
        R=torch.tensor(U,device='cuda');Q=normalize(q.double()@R);P=normalize(photo.double()@R)
        def scales(a):return -.5*a.abs().clamp_min(1.e-30).log()
        fixed=[scales((b@R).norm(dim=0)) for b in [B,proj]]
        dp=[*fixed,scales(P)];dq=[*fixed,scales(Q)]
        tp=[tangent(P,d) for d in dp];tq=[tangent(Q,d) for d in dq]
        rows=[];ls=[];err=0.
        for i in range(0,len(q),64):
            sl=slice(i,i+64);t,loss=mass(q[sl]@photo.T,y[sl],gl);ls.append(loss)
            ww=t@P;vals=[]
            for j in range(3):
                vals.append(torch.stack([(tq[j][sl]*ww).sum(1),(Q[sl]*(t@tp[j])).sum(1)],1))
                if i==0:
                    for z,d,expected in [(Q,dq[j],tq[j]),(P,dp[j],tp[j])]:
                        z0=z[:64];d0=d[:64] if d.ndim==2 else d
                        def at(e):return normalize(z0*(e*d0).exp())
                        diff=(at(1e-5)-at(-1e-5))/2e-5-expected[:64]
                        err=max(err,float(diff.abs().max()))
            rows.append(torch.stack(vals,2).cpu())
        assert err<1e-7;errs.append(err);parts.append(torch.cat(rows).numpy());print(parts[-1].mean(0),err,flush=True)
    np.savez_compressed(io.OUT/'gain.npz',x=np.stack(parts),loss=torch.cat(ls).numpy(),err=errs,code=io.sha(__file__),ref=io.sha(io.OUT/'basis.npz'),cache=log['sha256'],gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
