"""Location-specific log probability variation on a single original sketch."""
from direct_core import features,post,labels,init,save,t,np,verified,interval
from ranking_depth import measure,metrics
from template_retention import report
from stroke_erase import erase,Images,paths,load
from fill_choice_encode import visual
import time,multiprocessing as mp

CHECK=('test','p376','two','uniform','raw','order','fp','fp_word')


def tilt(q,w):
    r=q*w
    n=r.sum(1,keepdim=True)
    return t.where(n>0,r/t.where(n>0,n,1.),q)


def variation(Q,X,act,T,full=False):
    q=post(Q.double(),T)
    i,k=t.where(act)
    scores=90*X[i,k].double()@T.T
    lp=scores.log_softmax(1)
    n=act.sum(1,keepdim=True).double()
    def avg(z):
        # Segment boundaries are local to each sketch, including singletons.
        y=t.zeros_like(q)
        y.index_add_(0,i,z)
        return y/n.clamp_min(1)
    def sd(z):
        var=avg((z-avg(z)[i]).square())
        return t.where(n>1,var.sqrt(),0.)
    s=sd(lp)
    r=tilt(q,s)
    if not full:return r
    perm=t.tensor(np.random.default_rng(42).permutation(len(T)),device=T.device)
    idx=q.argsort(dim=1,descending=True,stable=True)
    order=t.empty_like(s).scatter_(1,idx,s.sort(dim=1,descending=True).values)
    inv=t.where(s>0,s.reciprocal(),0.)
    uni=t.where(n>0,avg(lp.exp()),q)
    out=dict(test=r,p376=q,uniform=uni,raw=tilt(q,sd(scores)),rms=tilt(q,avg((lp-q.log()[i]).square()).sqrt()),
             shuffled=tilt(q,s[:,perm]),order=tilt(q,order),inverse=tilt(q,inv))
    assert max(float((z.sum(1)-1).abs().max()) for z in out.values())<1e-9
    return out


def pixel_check(j,v,Q,X,act,T,P):
    _,g,_,q,_=paths('sketchy_'+j)
    def read(files,ids):
        ds=Images([files[i] for i in ids])
        return t.stack([ds[i] for i in range(len(ids))]).cuda()
    def score(a,b):
        r=variation(*erase(v,read(q,a))[:3],T)
        p=post(visual(v,read(g,b))[2].double(),T)
        return r@p.T
    n=12
    iq=np.linspace(0,len(q)-1,n,dtype=int).tolist()
    ie=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    u=variation(Q[iq],X[iq],act[iq],T)
    ref=u@P.T
    high=ref.argmax(1).tolist()
    a=t.stack([score([i],[k])[0,0] for i,k in zip(iq,ie)])
    b=score(iq,ie)
    c=score(iq[::-1]+iq[:3],high+ie[::-1]+ie)
    d=score(iq,high+ie)
    e=score(iq[::-1]+iq,ie)
    err=[a-b.diag(),b-ref[:,ie],b-c[:n,n:2*n].flip([0,1]),b-c[:n,2*n:].flip(0),b[:3]-c[n:,2*n:],
         b-d[:,n:],d-ref[:,high+ie],b-e[n:],b-e[:n].flip(0)]
    mx=[float(x.abs().max()) for x in err]
    z=variation(Q[iq],X[iq].flip(1),act[iq].flip(1),T)
    e=float((u-z).abs().max())
    assert max(mx)<2e-4 and e<1e-9
    pair=[]
    for idx,r in zip(iq[:3],u[:3]):
        lp=(90*X[idx,act[idx]].double()@T.T).log_softmax(1)
        sp=(lp[:,None]-lp[None]).square().mean((0,1)).sqrt()[None]
        actual=tilt(post(Q[idx:idx+1].double(),T),sp)
        pair.append(float((r-actual).abs().max()))
    assert max(pair)<1e-9
    return dict(errors=mx,strict_higher=int((ref.max(1).values>ref[:,ie].diag()).sum()),pairs=n,
                tol=2e-4,permute=e,rms_pairs=pair)


def official(k):
    it=metrics.metric_batches(zip(ranks[k],ys),ls,0 if split=='1' else 200,100 if split=='1' else 200,1)
    kd=100*t.cat(list(it)).double()
    err=float((kd-rows[k][:,[int(split)-1,int(split)+1]]).abs().max())
    assert err<.001
    return dict(n=len(ys),mean=kd.mean(0).tolist(),err=err)


@t.inference_mode()
def run(j,v):
    global ranks,ys,ls,rows,split
    start=time.monotonic()
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    P=post(B.double(),T)
    file='open'+j+'.npz'
    hashes[file]=verified((file,'open_encode'))
    with np.load(file) as src:
        Z=t.tensor(src['q'][:,0],device=T.device)
        Z[src['mass'][:,0]==0]=Q[src['mass'][:,0]==0]
    file='erase'+j+'.npz'
    hashes[file]=verified((file,'stroke_erase'))
    with np.load(file) as src:
        X,act=[t.tensor(src[k],device=T.device) for k in ('removed','active')]
    ck=pixel_check(j,v,Q,X,act,T,P)
    print('pixel',j,ck)
    names,L,Y,pi=labels(j)
    ys,ls,split=Y.cpu(),L.cpu(),j
    ranks={k:t.empty(len(Q),len(B),dtype=t.float32) for k in CHECK}
    rows={}
    stats=[]
    for i in range(0,len(Q),112):
        sl=slice(i,i+112)
        d=variation(Q[sl],X[sl],act[sl],T,True)
        d['two']=(d['p376']+post(Z[sl].double(),T))/2
        d['fp_word']=post(F[sl].double(),T)
        stats.append(t.stack([act[sl].sum(1),.5*(d['p376']-d['test']).abs().sum(1),
                              (d['p376'].argmax(1)!=d['test'].argmax(1)).double()],1))
        for k in ['fp',*d]:
            s=F[sl]@H.T if k=='fp' else d[k]@P.T
            a,r=measure(s[:,pi],L,Y[sl],k in ranks)
            rows.setdefault(k,[]).append(a)
            if r is not None:ranks[k][sl]=r
        if i%3360==0:print(j,i,round(time.monotonic()-start,1))
    out=report(j,names,rows,L,Y,ck,hashes)
    rows={k:t.cat(v) for k,v in rows.items()}
    print(j,out['delta']['p376'][0],out['delta']['uniform'][0])
    with mp.get_context('fork').Pool(processes=len(ranks)) as pool:
        out['kd']=dict(zip(ranks,pool.map(official,list(ranks))))
    ranks.clear()
    out.update(stats=t.cat(stats).mean(0).tolist(),workers=len(CHECK),seconds=time.monotonic()-start)
    save('ink_contrast',j,out)


if __name__=='__main__':
    init()
    v=load()
    for j in '12':run(j,v)
    print('DONE')
