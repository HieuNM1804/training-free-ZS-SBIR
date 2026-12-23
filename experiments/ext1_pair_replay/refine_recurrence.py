"""Identify the negative photos responsible for a precomputed AP delta."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3)
    ref,c=nt.cached();T,mu=rm.bank(c)
    def features(v,t):
        z=rm.embed(v,t,mu,False);a=z.sum(1)
        return z/a[:,None],a
    Q,_=features(c['q'].cuda(),T[0]);G,ag=features(c['g'].cuda(),T[1])
    g=torch.from_numpy(ref['g']).long().cuda()
    y=g[torch.from_numpy(ref['s']).long().cuda()]
    loga=ag.double().log()
    M=torch.stack([loga[g==k].mean() for k in range(25)])
    D=loga-M[g];m=torch.bincount(g)
    n=len(g);jmax=int(m.max())
    j=torch.arange(jmax+1,dtype=torch.double,device='cuda')
    den=torch.arange(1,n+1,dtype=torch.double,device='cuda')
    counts=torch.zeros(25,n,2,dtype=torch.long,device='cuda')
    effect=torch.zeros(25,n,dtype=torch.double,device='cuda')
    deltas=[];err=0.;wrong=0.
    for l in range(0,len(Q),128):
        sl=slice(l,l+128);c1=y[sl];num=m[c1,None]
        v=(Q[sl]@G.T).double()
        pos=c1[:,None]==g
        def rank(f):
            order=(v*f).argsort(-1,descending=True)
            ok=g[order]==c1[:,None];cum=ok.cumsum(-1)
            # Slot 0 is dummy. Each positive ordinal has exactly one write.
            rank=torch.zeros(len(c1),jmax+1,device='cuda',dtype=torch.double)
            rank.scatter_add_(1,cum*ok,den.expand_as(v)*ok)
            t=torch.empty_like(order).scatter_(1,order,cum)
            ap=((cum/den)*ok).sum(-1)/num[:,0]
            return t,rank,ap
        benefit=torch.zeros_like(v);ap=torch.zeros(len(c1),dtype=torch.double,device='cuda')
        for i,b in enumerate((torch.zeros_like(D),M[g])):
            for k,p in enumerate((0.,D*pos)):
                t,f,a=rank((b+p).exp())
                u,r,e=rank((b+(D if k else D*~pos)).exp())
                w=torch.where((j<=num)&(j>0),j/(num*f*r).clamp_min(1.),0.)
                pre=w.cumsum(1)
                d=(pre.gather(1,u)-pre.gather(1,t)).masked_fill(pos,0.)
                err=max(err,float((d.sum(1)-(e-a)).abs().max()))
                benefit.add_(d,alpha=.25);ap.add_(e-a,alpha=.25)
                if i==k:
                    t0=t if i==0 else u
                    counts[:,:,i].index_add_(0,c1,(num-t0).masked_fill(pos,0))
        effect.index_add_(0,c1,benefit)
        wrong=max(wrong,float((benefit*D).max()))
        deltas.append(ap.cpu())
        if l%4096==0:print(l,err,wrong,flush=True)
    assert err<1.e-10 and wrong<1.e-11
    out=torch.cat(deltas).numpy()
    print('N',out.mean(),flush=True)
    np.savez_compressed(io.OUT/'refine_recurrence.npz',count=counts.cpu().numpy().astype('i4'),
        effect=effect.cpu().numpy().astype('f4'),N=out,err=err,wrong=wrong,code=io.sha(__file__),
        ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),
        gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
