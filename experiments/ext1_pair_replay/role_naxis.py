"""Ext1 fixed-score diagnosis of one-dimensional competition."""
from .role_b1inverse import source,pv,io,t,np,metric,nt,normalize
from pathlib import Path
import os

def cap(a,b,lab,y,check):
    out=[];err=0.
    for sl in range(0,len(y),8):
        x,z=a[sl:sl+8],b[sl:sl+8]
        ok=lab[None,:]==y[sl:sl+8,None]
        n=ok.sum(1);idx=ok.float().topk(int(n.max()),1).indices
        valid=t.arange(idx.size(1),device=x.device)[None,:]<n[:,None]
        ar=x.gather(1,idx);br=z.gather(1,idx)
        neg=x.masked_fill(ok,-t.inf);count=[]
        for l in range(0,idx.size(1),384):
            j=slice(l,l+384)
            c=(neg[:,None,:]>ar[:,j,None])&(z[:,None,:]>br[:,j,None])
            count.append(c.sum(2,dtype=t.int32))
        w=t.cat(count,1).masked_fill(~valid,len(lab)+1).sort(1).values
        pos=t.arange(1,1+w.size(1),device=x.device,dtype=t.double)[None,:]
        u=(valid*pos/(pos+w)).sum(1)/n
        if check and sl==0:
            i=ok[0];v=x[0];r=z[0]
            manual=(((v[~i,None]>v[i])&(r[~i,None]>r[i])).sum(0)).sort().values
            assert t.equal(manual,w[0,:len(manual)].long())
            for t0 in [0.,.5,1.]:
                s=(1-t0)*v.double()+t0*r.double();h=i[s.argsort(descending=True)]
                ap=(h*h.cumsum(0)/t.arange(1,len(h)+1,device=s.device,dtype=t.double)).sum()/h.sum()
                err=max(err,float(ap-u[0]))
        out.append(u)
    return t.cat(out),err

@t.inference_mode()
def run():
    io.setup();t.set_num_threads(2);r,c=nt.cached();tag=Path(__file__).stem
    B=tag=='role_baxis';key='B' if B else 'N';q=c['q'].cuda();g=c['g'].cuda()
    if B:
        m=pv.rebuild(*c['W']);Q=pv.query(m,q,601,30.);G=g
    else:
        X,T=c['N'].cuda();G=t.cat([(100*(x@T.T)).softmax(1) for x in g.split(512)])
    y=t.from_numpy(r['g']);ys=y[r['s']];rows=[];err=0.
    for l in range(0,len(q),64):
        h=slice(l,l+64);z=q[h]
        logits=source(m,z) if B else 100*(z@X.T)
        pr=logits.softmax(1);weight,idx=pr.max(1)
        rest=logits.scatter(1,idx[:,None],-t.inf).softmax(1)
        if B:
            A=m.output_atoms[idx];D=rest@m.output_atoms
            H=normalize(A,dim=1).float();R=normalize(D,dim=1).float();base=Q[h]
            wh=weight*A.norm(dim=1);wr=(1-weight)*D.norm(dim=1)
            alpha=wh/(wh+wr)
        else:
            base=pr;R=rest;alpha=weight.double()
        b0=base@G.T;h0=H@G.T if B else G[:,idx].T.contiguous();r0=R@G.T
        mid=h0.double()*alpha[:,None]+r0.double()*(1-alpha[:,None]);metrics=[]
        for a in [b0,h0,r0]:
            scores=a.cpu();metrics.append(t.cat([metric.evaluate.batched_metrics(scores,ys[h],y,u,v) for u,v in [(0,100),(200,200)]],1).double())
        for a in [h0,r0]:
            cr,e=cap(mid,a.double(),y.cuda(),ys[h].cuda(),l==0);err=max(err,e);metrics.append(cr.cpu()[:,None])
        metrics.append(weight.double().cpu()[:,None]);rows.append(t.cat(metrics,1))
        if l%2048==0:print(l,err,flush=True)
    o=t.cat(rows).numpy();print(o.mean(0));assert err<1e-8
    np.savez_compressed(io.OUT/(tag+'.npz'),data=o,code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),ev=io.sha(metric.evaluate.__file__),dev=os.environ['CUDA_VISIBLE_DEVICES'],gpu=t.cuda.get_device_name(),check=err)
if __name__=='__main__':run()
