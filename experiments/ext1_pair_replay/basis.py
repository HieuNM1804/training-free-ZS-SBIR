"""Negative controls for the dependence of signed pooling on coordinates."""
import numpy as np, torch
from torch.nn.functional import normalize
from .head_pairs import io,freeze
from . import ref_bilinear as bl

@torch.inference_mode()
def run():
    io.setup();q,f,log=bl.messages('sketch');g=freeze.source('photo')[0]['visual'].cuda()
    _,gl,src=io.labels();y=gl[src];h=np.ones((1,1));out=[];errs=[]
    for _ in range(9):h=np.block([[h,h],[h,-h]])
    u,r=np.linalg.qr(np.random.default_rng(42).normal(size=(512,512)))
    for j,U in enumerate((np.eye(512),h/np.sqrt(512),u*np.sign(r.diagonal()))):
        assert np.max(abs(U.T@U-np.eye(512)))<1e-10
        R=torch.tensor(U,device='cuda');G=(g.double()@R).float();p=normalize(bl.signed_root(G));rows=[];err=0.
        for i in range(0,len(f),64):
            sl=slice(i,i+64);Q=q[sl];t=(Q.double()@R).float();F=(f[sl].double()@R).float()
            A=normalize(bl.signed_root(t.transpose(1,2)@t).flatten(1)).view(-1,512,512)
            full=torch.cat([((A@z.T)*z.T).sum(1) for z in p.split(1024)],1)
            s=f[sl]@g.T
            err=max(err,float((s-F@G.T).abs().max()),float((Q@g[:32].T-t@G[:32].T).abs().max()))
            sim=[s.square(),(normalize(bl.signed_root(F))@p.T).square(),full]
            rows.append(torch.stack([bl.score.evaluate.batched_metrics(v.cpu(),y[sl],gl,0,100) for v in sim],1))
        x=torch.cat(rows).numpy();print(j,x.mean(0,dtype=float),err,flush=True);assert err<1e-5
        out.append(x);errs.append(err)
    np.savez_compressed(io.OUT/'basis.npz',x=np.stack(out),err=errs,code=io.sha(__file__),bl=io.sha(bl.__file__),ref=io.sha(io.OUT/'source_excess.npz'),cache=log['sha256'],gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
