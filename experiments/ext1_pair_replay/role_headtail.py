"""Full and truncated AP accounting for identical vocabulary endpoints."""
from .radial import io,torch as t,np,metric
from . import native_ties as nt,refine_measure as rm

@t.inference_mode()
def run():
    io.setup();t.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    g=t.from_numpy(r['g']).long();y=g[r['s']];n=g.bincount();N=len(g)
    assert (N,len(y))==(17100,14179)
    A=[];err=0.;old=[];den=t.arange(1,N+1,dtype=t.double)
    for z in [False,True]:
        def enc(x,h):return rm.embed(x,h,mu,False) if z else (100*(x@h.T)).softmax(1)
        Q,G=[enc(c[k].cuda(),h) for k,h in zip(('q','g'),T)];rows=[]
        for l in range(0,len(y),64):
            sl=slice(l,l+64);a=y[sl];v=(Q[sl]@G.T).cpu();u=((v+1)*.5).clamp(t.finfo(v.dtype).eps,1.)
            k=n[a];o=u.topk(N,1).indices;b=u.topk(200,1).indices
            H=g[o]==a[:,None];B=g[b]==a[:,None];m=B.sum(1)
            P=H*H.cumsum(1)/den;D=B*B.cumsum(1)/den[:200]
            head=P[:,:200].sum(1)/k;tail=P[:,200:].sum(1)/k
            fixed=D.sum(1)/200;ap=D.sum(1)/m.clamp_min(1)
            V=t.stack([head+tail,ap,head,tail,fixed,ap-fixed,m/200,(m==0).double(),(B!=H[:,:200]).any(1).double()],1)
            for j,(cut,p) in enumerate([(0,100),(200,200)]):
                ref=metric.metrics.evaluate_batch([(v[-1],a[-1])],g,cut,p)
                err=max(err,float(abs(V[-1,j]-ref[0,0])));assert err<1e-6
            if not z:old.append((b,D))
            else:
                h,E=old[l//64];seen=t.zeros_like(u,dtype=t.bool)
                common=seen.scatter_(1,h,True).gather(1,b);stay=seen.zero_().scatter_(1,b,True).gather(1,h)
                V=t.cat([V,t.stack([(D*~common).sum(1),(E*~stay).sum(1),(D*common-E*stay).sum(1),(B*~common).sum(1),(g[h].eq(a[:,None])*~stay).sum(1),(~common).sum(1)],1)/200],1)
            rows.append(V)
        R=t.cat(rows);A.append(t.stack([R[y==i].sum(0) for i in range(25)]).numpy());print(z,R.mean(0),flush=True);del Q,G
    np.savez_compressed(io.OUT/'role_headtail.npz',U=A[0],Z=A[1],n=y.bincount(),err=err,gpu=t.cuda.get_device_name(),ref=io.sha(io.OUT/'native_support.npz'),code=io.sha(__file__),rm=io.sha(rm.__file__),ev=io.sha(metric.evaluate.__file__))
if __name__=='__main__':run()
