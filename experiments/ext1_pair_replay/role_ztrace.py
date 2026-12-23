"""Fixed original z rankings. No cross-image feature extraction in retrieval."""
from pathlib import Path
from .role_b1trace import t,io,nt,np,normalize,wb
from . import refine_measure as rm
from .radial import metric


def charges(k,labels,source,y):
    order=((k.cpu()+1)*.5).topk(len(y),1).indices.cuda()
    yes=(y[order]==labels[:,None])
    rank=t.arange(1,len(y)+1,device=k.device,dtype=t.double)
    earlier=(~yes).cumsum(1)
    cost=yes.double()/(yes.sum(1,keepdim=True)*rank)
    stripped=cost*(order!=source[:,None])
    dst=[]
    for c in (cost,stripped):
        pos=c*earlier
        neg=c.flip(1).cumsum(1).flip(1)*(~yes)
        dst.extend([t.empty_like(k,dtype=t.double).scatter_(1,order,v) for v in (pos,neg)])
    return t.stack(dst),earlier[yes].sum()


def project(v,U):
    return normalize(v.ln_post(U)@v.proj,dim=-1)


def states(v,c,role):
    key=['q','g'][role]
    path=io.META/('trace601_'+key+'.pt')
    raw=t.load(path,weights_only=True,mmap=True)
    assert raw.shape==(len(c[key]),25,768)
    results=[]
    for batch in raw.split(64):
        x=batch.cuda()
        rows=[project(v,z.contiguous()) for z in x.unbind(1)]
        results.append(t.stack(rows,1))
    mat=t.cat(results)
    assert t.equal(mat[:,-1],c[key].cuda())
    return mat,io.sha(path)


@t.inference_mode()
def run():
    reader=wb.setup()
    r,c=nt.cached()
    T,mu=rm.bank(c)
    X,hq=states(reader.visual,c,0)
    Y,hg=states(reader.visual,c,1)
    g,src=[t.from_numpy(r[k]).cuda().long() for k in ('g','s')]
    cls=g[src]
    Q,G=[rm.embed(c[k].cuda(),a,mu,False) for k,a in zip(('q','g'),T)]
    assert len(g)==17100 and len(Q)==14179
    readings=[]
    keep=(src.bincount()[src]>1)
    print("paired",int(keep.sum()),flush=True)
    group=t.zeros(25,2,5,2,25,dtype=t.double,device='cuda')
    sums=t.zeros(25,2,4,dtype=t.double,device='cuda')
    paired=t.zeros_like(group)
    budget=t.zeros_like(sums)
    ap=[];errs=[];pairs=0
    for l in range(0,len(Q),64):
        sl=slice(l,l+64)
        k=Q[sl]@G.T
        w,n=charges(k,cls[sl],src[sl],g)
        pairs+=int(n)
        loss=w.sum(2)
        ap0=metric.evaluate.batched_metrics(k.cpu(),cls[sl].cpu(),g.cpu(),0,100)[:,0]
        ap.append(ap0)
        # Reconstruct conditional word measures in double precision. Small raw
        # scores need a relative denominator computed from the same vectors.
        x=Q[sl].double()
        if not l:
            B=G.double()
            U=T.double()
        den=x@B.T
        assert den.min()>0
        h=t.stack([(v/den)@B for v in w])*x
        close=(h.sum(-1)-loss).abs().max()
        errors=t.stack([close,(loss[::2]-loss[1::2]).abs().max(),(1-loss[0]-ap0.cuda()).abs().max()])
        errs.append(errors)
        assert float(errors.max())<1.e-6
        D=h[::2]-h[1::2]
        overlap=t.minimum(h[::2],h[1::2]).sum(2)
        basic=t.stack([loss[::2],overlap,D[:,:,601:].sum(2),D.square().sum(2)],-1)
        # Same 2 x 512 text directions for all layer and image comparisons.
        directions=t.stack([D@u for u in U],2).transpose(0,1)
        readings.append(directions)
        for label in cls[sl].unique().tolist():
            select=cls[sl]==label
            sums[label]+=basic[:,select].sum(1)
            budget[label]+=basic[:,select & keep[sl]].sum(1)
        if l%2048==0:
            print(l,n.item(),errors.tolist(),flush=True)
    del Q,G,B,U,T,h,den
    t.cuda.empty_cache()
    # The image comparisons are performed only after every score has been computed.
    R=t.cat(readings)
    pool=X.new_zeros((len(Y),25,512),dtype=t.double).index_add_(0,src,X.double())
    count=src.bincount(minlength=len(Y)).double()[:,None,None]
    sums_cls=X.new_zeros((25,25,512),dtype=t.double).index_add_(0,cls,X.double())
    counts_cls=cls.bincount().double()[:,None,None]
    means=sums_cls/counts_cls
    for l in range(0,len(X),128):
        sl=slice(l,l+128)
        ids=src[sl];cats=cls[sl];fr=count[ids];x=X[sl].double()
        visits=(x,(pool[ids]-x)/(fr-1).clamp_min(1),
                (sums_cls[cats]-pool[ids])/(counts_cls[cats]-fr),
                (means.sum(0)-means[cats])/24,Y[ids].double())
        logged=t.stack([100*(R[sl]@a[:,None].mT) for a in visits],2)
        for label in cats.unique().tolist():
            take=cats==label
            group[label]+=logged[take].sum(0)
            paired[label]+=logged[take & keep[sl]].sum(0)
    print('sums',sums.sum(0),pairs,flush=True)
    np.savez_compressed(io.OUT/'role_ztrace.npz',sums=sums.cpu().numpy(),logs=group.cpu().numpy(),paired=paired.cpu().numpy(),budget=budget.cpu().numpy(),
        ap=t.cat(ap).numpy(),errs=t.stack(errs).amax(0).cpu().numpy(),pairs=pairs,seed=42,
        g=g.cpu().numpy(),src=src.cpu().numpy(),sk=hq,ph=hg,code=io.sha(__file__),nt=io.sha(nt.__file__),
        rm=io.sha(rm.__file__),wb=io.sha(wb.__file__),cache=r['cache'],ev=io.sha(metric.evaluate.__file__),
        ck=io.visual.CHECKPOINT_SHA,ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
