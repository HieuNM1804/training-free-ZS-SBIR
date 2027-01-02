"""Do false candidate photos win through patches that attract arbitrary CLIP concepts?"""
import hashlib,time
from direct_core import features,labels,t,np,interval
from fp_reflect_encode import paths,Images,tokens
from shared_rival_limit import reference
from pair_language import shots,grade,earlier,record,main
from patch_write import PERM


def probes(T):
    # Use a Haar orthogonal matrix to retain all pairwise word cosines.
    z=np.random.default_rng(42).standard_normal((512,512))
    q,r=np.linalg.qr(z)
    q=t.tensor(q*np.sign(np.diag(r)),device=T.device)
    assert float(abs(q.T@q-t.eye(512,device=q.device)).max())<1.e-10
    a=T.double()
    b=a@q
    assert float(abs(a[:128]@a.T-b[:128]@b.T).max())<1.e-10
    return (a,b),hashlib.sha256(q.cpu().numpy().tobytes()).hexdigest()


def counts(x,banks):
    out=[]
    index=t.arange(len(x),device=x.device)[:,None]*49
    for T in banks:
        sim=x.double()@T.T
        ids=sim.argmax(1)
        val=t.bincount((index+ids).flatten(),minlength=len(x)*49).view(-1,49)
        assert (val.sum(1)==len(T)).all()
        out.append(val)
    return t.stack(out+[out[0][:,PERM]],1)


def scores(x,h):
    z=x@h.T
    return z.max(1)


def check(j,m,h,x,T,c,s,n=8):
    _,g,_,q,_=paths('sketchy_'+j)
    def raw(ds,ix):
        a=Images([ds[k] for k in ix])
        return t.stack([a[i] for i in range(len(ix))]).cuda()
    def calc(a,b):
        u=tokens(m,raw(q,a))[:,1:]
        v=tokens(m,raw(g,b))[:,0]
        score,idx=scores(u,v)
        # Bank rebuilt from fixed texts each time. No labels or other image available.
        return score,idx,counts(u,probes(T)[0])
    iq=np.linspace(0,len(q)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    ref=s[iq]
    high=ref.argmax(1).tolist()
    single=[calc([i],[k]) for i,k in zip(iq,ig)]
    a=t.cat([v[0] for v in single]).flatten()
    b,ib,cb=calc(iq,ig)
    d,id_,cd=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    e,ie,ce=calc(iq,high+ig)
    f,if_,cf=calc(iq[::-1]+iq,ig)
    errors=[a-b.diag(),b-ref[:,ig],b-d[:n,n:2*n].flip([0,1]),b-d[:n,2*n:].flip(0),
            b[:3]-d[n:,2*n:],b-e[:,n:],e-ref[:,high+ig],b-f[n:],b-f[:n].flip(0)]
    mx=max(float(v.abs().max()) for v in errors)
    assert mx<2.e-4
    ids=t.cat([v[1] for v in single]).flatten()
    assert all(t.equal(z,ib) for z in (id_[:n,n:2*n].flip([0,1]),ie[:,n:],if_[n:]))
    assert t.equal(ids,ib.diag())
    # A winner can change only at a near tie. Report any count differences.
    diff=max(int((cb-z).abs().max()) for z in (c[iq],t.cat([v[2] for v in single]),cd[:n].flip(0),ce,cf[n:]))
    one=x[iq].double()
    other=t.stack([counts(z[None],probes(T)[0])[0] for z in one])
    assert t.equal(c[iq],other)
    return dict(pairs=n,max_abs=mx,tol=2.e-4,identical_ids=True,max_count_drift_from_pixels=diff,
                exact_counts_fixed_vectors=True,higher=int((ref.amax(1)>ref[:,ig].diag()).sum()))


def audit(y,order,hit,c,winner,left,right):
    # Match positive and negative changes in BOTH directions for each sketch.
    before=hit[:,left:right-1]
    after=hit[:,left+1:right]
    keep=(before&~after).any(1)&(after&~before).any(1)
    ix,col=t.where((before!=after)&keep[:,None])
    ok=before[ix,col]
    pos=order[ix,col+left+(~ok).long()]
    neg=order[ix,col+left+ok.long()]
    i=winner[ix,pos].long()
    k=winner[ix,neg].long()
    a=c[ix,:,i]
    b=c[ix,:,k]
    # Equal weight per query and direction. Tied counts receive half a vote.
    key=(ix*2+ok.long()).cpu().numpy()
    n=np.bincount(key,minlength=2*len(y))
    valid=keep.cpu().numpy()
    def balance(v):
        return (np.bincount(key,weights=v.double().cpu().numpy(),minlength=len(n))/
                np.maximum(n,1)).reshape(-1,2)[valid].mean(1)
    cl=y[keep].cpu().numpy()
    def ci(z):return interval(z,cl)
    wins=[balance(50+50*(r-l).sign()) for l,r in zip(a.T,b.T)]
    stats={}
    for u,name in enumerate(['words','rotated','shuffled']):
        stats[name]=dict(win=ci(wins[u]),positive=float(balance(a[:,u]).mean()),
            negative=float(balance(b[:,u]).mean()),ties=ci(balance(100*(a[:,u]==b[:,u]))),
            gap=ci(wins[0]-wins[u]))
    return dict(n=len(cl),classes=len(np.unique(cl)),pairs=len(i),positive_first=int(ok.sum()),
        same_position=ci(balance(100*(i==k))),metrics=stats)


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    old=earlier(j,sha,'fp_shared_write')
    T=T.double()
    s=reference(f,Q,None,h,B,T)
    ck=shots(j,m,reference,s,T)
    banks,sha['rotation']=probes(T)
    x=V[:,1:].cuda()
    count=[]
    sim=[]
    ids=[]
    for i in range(0,len(x),96):
        z=x[i:i+96]
        count.append(counts(z,banks))
        v,w=scores(z,h)
        sim.append(v)
        ids.append(w.byte())
        if i%3840==0:print(j,i,flush=True)
    c=t.cat(count)
    winner=t.cat(ids)
    s['max_patch']=t.cat(sim)
    ck['probe']=check(j,m,h,x,T,c,s['max_patch'])
    print(j,ck['probe'],flush=True)
    rows,ranks,metrics,maps,L,Y=grade(j,s)
    for k in old['metrics'].keys()&s.keys():
        assert abs(np.subtract(metrics[k],old['metrics'][k])).max()<1.e-6
    _,_,_,pi=labels(j)
    z={}
    for k,key in ranks.items():
        # KD replay stores one monotone score per permuted gallery position.
        rank=t.cat([v.cuda().argsort(dim=1,descending=True)[:,:1000].contiguous() for v in key.split(384)])
        hit=L[rank]==Y[:,None]
        order=pi[rank]
        # The paired metric table stores (hits / 100) * 100 in float64.
        err=float(abs(hit[:,:200].sum(1).cpu().numpy()-maps[k][:,4]).max())
        print(j,k,'hit roundoff',err,flush=True)
        assert err<1.e-10
        ck[k+'_hit_roundoff']=err
        z[k]={str(lo+1):audit(Y,order,hit,c,winner,lo,hi) for lo,hi in [(0,200),(200,1000)]}
        print(j,k,[(l,v['metrics']['words']['win'],v['metrics']['rotated']['gap']) for l,v in z[k].items()],flush=True)
    record('patch_popularity',j,sha,ck,metrics,rows,ranks,L,Y,start,diagnostic_only=z,
           permutation=PERM,bootstrap_by_class=10000,bank_size=len(T),
           distinct=(c>0).double().sum(2).mean(0).tolist(),max_votes=c.amax(2).double().mean(0).tolist())


if __name__=='__main__':main(run)
