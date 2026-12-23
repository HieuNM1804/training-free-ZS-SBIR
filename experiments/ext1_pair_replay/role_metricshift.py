"""Auxiliary Ext-1 depth audit using frozen rankings and both original cutoffs."""
from .radial import io,torch,np,metric
from . import native_ties as nt,refine_measure as rm,paired_rivals as pv

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    x,g=c['q'].cuda(),c['g'].cuda()
    b=pv.query(pv.rebuild(*c['W']),x,601,30.)
    wq,wg=[(100*(a@t.T)).softmax(1) for a,t in zip((x,g),c['W'].cuda())]
    labels=torch.from_numpy(r['g']).long();y=labels[r['s']]
    assert (len(x),len(g))==(14179,17100)
    tags=['B1','W0','product','U','h','z'];sums=[];errors=[]
    for key in tags:
        def encode(a,t):
            if key=='U':return (100*(a@t.T)).softmax(1)
            z=rm.embed(a,t,mu,False)
            return z/z.sum(1,keepdim=True) if key=='h' else z
        if key in tags[3:]:Q,G=encode(x,T[0]),encode(g,T[1])
        out=[];err=0.
        for l in range(0,len(x),64):
            sl=slice(l,l+64)
            if key=='B1':v=b[sl]@g.T
            elif key=='W0':v=wq[sl]@wg.T
            elif key=='product':v=(b[sl]@g.T)*(wq[sl]@wg.T)
            else:v=Q[sl]@G.T
            v=v.cpu();assert torch.isfinite(v).all()
            vals=[]
            for k,pk in ((0,100),(200,200)):
                a=metric.evaluate.batched_metrics(v,y[sl],labels,k,pk)
                ref=metric.metrics.evaluate_batch([(v[-1],y[sl][-1])],labels,k,pk)
                err=max(err,float((a[-1]-ref[0]).abs().max()));assert err<1e-6
                vals.append(a)
            out.append(torch.cat(vals,1))
        u=torch.cat(out).double()
        sums.append(torch.stack([u[y==j].sum(0) for j in range(25)]).numpy())
        print(key,u.mean(0).tolist(),err,flush=True);errors.append(err)
        if key in tags[3:]:del Q,G
    np.savez_compressed(io.OUT/'role_metricshift.npz',tags=tags,sums=sums,n=y.bincount().numpy(),err=errors,
        code=io.sha(__file__),rm=io.sha(rm.__file__),pv=io.sha(pv.__file__),ev=io.sha(metric.evaluate.__file__),
        ref=io.sha(io.OUT/'native_support.npz'),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
