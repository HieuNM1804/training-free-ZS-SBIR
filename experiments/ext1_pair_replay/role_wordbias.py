"""CLS-only contextual calibration. Fixed likelihood ratio under frozen prior."""
from .radial import io,torch as t,np,metric
from . import native_ties as nt,refine_measure as rm,role_origin as origin

@t.inference_mode()
def run():
    io.setup();t.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    u=origin.isolated().float();assert abs(u.norm()-1)<1e-5
    x,w=c['q'].cuda(),c['g'].cuda()
    def encode(v,i,k):
        return rm.embed(v-u if k else v,T[i],mu,False)
    g=t.from_numpy(r['g']).long();y=g[r['s']];assert (len(y),len(g))==(14179,17100)
    sums=[];err=0.
    for i,j in [(0,0),(1,0),(0,1),(1,1)]:
        Q=encode(x,0,i);G=encode(w,1,j)
        for a,v,k,h in [(Q,x,i,0),(G,w,j,1)]:
            t.testing.assert_close(a[:1],encode(v[:1],h,k),atol=1e-5,rtol=1e-4)
            log=100*(v[:24].double()@T[h].double().T-k*(u.double()@T[h].double().T))
            m=mu.double();alt=(log+m.log()).softmax(1)*(m.min()/m).sqrt()
            t.testing.assert_close(a[:24].double(),alt,atol=2e-5,rtol=1e-4)
        rows=[]
        for l in range(0,len(x),64):
            sl=slice(l,l+64);v=(Q[sl]@G.T).cpu();assert v.min()>=0 and v.max()<1.00001
            out=[]
            for mk,pk in [(0,100),(200,200)]:
                a=metric.evaluate.batched_metrics(v,y[sl],g,mk,pk)
                b=metric.metrics.evaluate_batch([(v[-1],y[sl][-1])],g,mk,pk)
                err=max(err,float((a[-1]-b[0]).abs().max()));assert err<1e-6
                out.append(a)
            rows.append(t.cat(out,1))
        h=t.cat(rows).double();del Q,G
        sums.append(t.stack([h[y==k].sum(0) for k in range(25)]).numpy())
        print(i,j,h.mean(0).tolist(),err,flush=True)
    means=[]
    for z,lab,V in [(x,y,T[0]),(w,g,T[1])]:
        L=lab.cuda();a=t.stack([z[L==i].double().mean(0) for i in range(25)]+[u.double()])
        h=100*a@V.double().T;p=mu.double()/mu.double().sum()
        means.append((h-(h@p)[:,None])*p.sqrt())
    H=t.cat(means)
    np.savez_compressed(io.OUT/'role_wordbias.npz',sums=sums,n=y.bincount().numpy(),gram=(H@H.T).cpu().numpy(),err=err,code=io.sha(__file__),rm=io.sha(rm.__file__),orig=io.sha(origin.__file__),ev=io.sha(metric.evaluate.__file__),ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name())
if __name__=='__main__':run()
