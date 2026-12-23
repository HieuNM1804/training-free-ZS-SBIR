from .head_pairs import io,freeze
from .flat_origin import read
from experiments.ext1_visual_error_audit.mvp import score
import torch,numpy as np

@torch.inference_mode()
def run():
    io.setup();v,old,op,log=freeze.cached('sketch')
    a=[];b=[]
    for i in range(0,len(v),64):
        sl=slice(i,i+64);t=v[sl].cuda();w=old['attention'][sl].cuda()
        _,r,_=read(t,w,old['edge'][sl].cuda(),op);b.append(r.double())
        a.append((freeze.linear(t.mean(2).flatten(1),op)/freeze.pool(t,w,op).norm(dim=1,keepdim=True)).double())
    _,gl,src=io.labels();ids,j=src.unique(return_inverse=True);c=gl[ids].cuda();j=j.cuda()
    x=torch.cat(a);avg=x.new_zeros(len(ids),512);avg.index_add_(0,j,x/j.bincount()[j,None])
    h=torch.stack([avg[c==k].mean(0) for k in range(25)])
    u=((h.sum(0)-h[c]+(100*h[c]-avg)/99)/25)[j]
    y=gl[src];l=gl.cuda();g=freeze.source('photo')[0]['visual'].cuda().double()
    q=old['visual'].cuda().double();f=torch.cat(b);out={}
    gc=torch.stack([g[l==k].mean(0) for k in range(25)])
    for name,base,change in [('initial',q,-u),('proxy',q-u,u-f)]:
        rows=[]
        for i in range(0,len(q),64):
            sl=slice(i,i+64);t=base[sl]@g.T;d=change[sl]@g.T
            b=(change[sl]@gc.T)[:,l];w=d-b
            b2=(b-b.mean(1,keepdim=True)).square().mean(1)
            w2=w.square().mean(1)
            assert (d.var(1,correction=0)-b2-w2).abs().max()<1e-12
            def ap(z,scale):
                z=(z/scale).float();assert z.abs().max()<1
                return score.evaluate.batched_metrics(z.cpu(),y[sl],gl,0,100)[:,0].double().cuda()
            aa=ap(t,base[sl].norm(dim=1,keepdim=True))
            e=ap(t+d,(base[sl]+change[sl]).norm(dim=1,keepdim=True))
            ab=ap(t+b,2.);aw=ap(t+w,2.)
            rows.append(torch.stack([aa,ab,aw,e,b2,w2],1))
        out[name]=torch.cat(rows).cpu().numpy();print(name,out[name].mean(0),flush=True)
    np.savez_compressed(io.OUT/'partition_ap.npz',**out,err=0.,code=io.sha(__file__),cache=log['sha256'],gpu=torch.cuda.get_device_name())

if __name__=='__main__':run()
