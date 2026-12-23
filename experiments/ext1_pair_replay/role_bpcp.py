"""Single-image precision correction and equal-angle opposite control."""
import os
from pathlib import Path
from torch.nn import functional as F
from .role_ztrace import io,t,np,metric,nt,wb
from .role_b1inverse import pv

from . import role_bpatchanchor as reads

def solve(q,P):
    q=F.normalize(q.double(),dim=1)
    P=P.double();R=P-P.mean(1,True);K=R@R.mT
    tr=R.square().sum((1,2));t0=K.square().sum((1,2))/tr.clamp_min(1.e-30)
    t0=t.where(tr>1.e-24,t0,1.)[:,None,None]
    system=K+t0*t.eye(49,device=P.device,dtype=P.dtype)
    h=t.linalg.solve(system.cpu(),(R@q[:,:,None]).cpu()).to(P.device)
    x=q[:,:,None]-R.mT@h
    res=(x+R.mT@(R@x)/t0-q[:,:,None]).abs().max()
    u=F.normalize(x.squeeze(2),dim=1);cos=(u*q).sum(1,True);v=2*cos*q-u
    e=t.stack((res,(v.norm(dim=1)-1).abs().max(),((v*q).sum(1,True)-cos).abs().max()))
    assert e.max()<1e-9
    return u.float(),v.float(),e,cos.flatten()

def extract(reader,paths,cache):
    rows=[];err=[];stat=[]
    for Z,_,checks in reads.extract(reader,{'q':cache}):
        q=Z[:,0].contiguous();u,v,e,cos=solve(q,Z[:,2:51]);stat.append(cos)
        rows.append(t.stack((q,u,v),1));err.append(t.cat((checks.double(),e)))
        if len(rows)%80==0:print(len(rows)*64,flush=True)
    return t.cat(rows),t.stack(err).amax(0),t.cat(stat)

@t.inference_mode()
def run(path=__file__):
    reader=wb.setup();r,c=nt.cached();tag=Path(path).stem
    B=tag=='role_bpcp';k='B' if B else 'N'
    if B:m=pv.rebuild(*c['W'])
    else:T=c['N'].cuda()
    err=[];features=[]
    for i,key in enumerate(['q','g']):
        if i:X=c[key].cuda()[:,None,:]
        else:X,e,cos=extract(reader,io.paths()[i],c[key]);err.append(e)
        f=[];
        for x in (X[:,:1] if i else X).unbind(1):
            x=x.contiguous()
            if B:

                f.append(x if i else pv.query(m,x,601,30.))
            else:
                a=t.empty(len(x),T.size(1),device='cuda',dtype=x.dtype)
                for l in range(0,len(x),512):
                    a[l:l+512]=(100*(x[l:l+512]@T[i].T)).softmax(1)
                f.append(a)
        features.append(f)
    Q,G=features;out=[];g=t.from_numpy(r['g']);y=g[r['s']]
    for l in range(0,len(y),64):
        h=slice(l,l+64);row=[]
        for i,j in [(0,0),(1,0),(2,0)]:
            s=(Q[i][h]@G[j].T).cpu()
            row.append(t.cat([metric.evaluate.batched_metrics(s,y[h],g,a,b) for a,b in [(0,100),(200,200)]],1))
        out.append(t.stack(row,1))
        if l%4096==0:print(k,l,flush=True)
    x=t.cat(out).double();print(x.mean(0),flush=True)
    a=t.zeros(25,3,4,dtype=t.double).index_add_(0,y.long(),x)
    diff=(x[:,0,:2]-t.from_numpy(r[k][:,:2])).abs()
    np.savez_compressed(io.OUT/(tag+'.npz'),sums=a.numpy(),cos=cos.float().cpu().numpy(),read=io.sha(reads.__file__),seed=42,ap=x[:,:,[0,2]].float().numpy(),maxerr=diff.max(0).values.numpy(),mae=diff.mean(0).numpy(),check=t.stack(err).cpu().numpy(),code=io.sha(path),body=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),ev=io.sha(metric.evaluate.__file__),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),wb=io.sha(wb.__file__),ck=io.visual.CHECKPOINT_SHA)
if __name__=='__main__':run()
