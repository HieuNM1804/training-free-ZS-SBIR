"""Shared pixel and KD checks. fn must rebuild the photo index in its own scope."""
from direct_core import t,np
from fill_choice_encode import Images,visual,paths
from ranking_depth import metrics
import multiprocessing as mp


def pixels(j,v,fn,scores,n=12):
    _,g,_,q,_=paths('sketchy_'+j)
    def read(files,ids):
        ds=Images([files[k] for k in ids])
        return visual(v,t.stack([ds[k] for k in range(len(ids))]).cuda())
    def score(a,b):return fn(read(q,a),read(g,b))
    iq=np.linspace(0,len(q)-1,n,dtype=int).tolist()
    ie=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    ref=scores(iq)
    high=ref.argmax(1).tolist()
    a=t.stack([score([i],[k])[0,0] for i,k in zip(iq,ie)])
    b=score(iq,ie)
    c=score(iq[::-1]+iq[:3],high+ie[::-1]+ie)
    d=score(iq,high+ie)
    e=score(iq[::-1]+iq,ie)
    err=[a-b.diag(),b-ref[:,ie],b-c[:n,n:2*n].flip([0,1]),b-c[:n,2*n:].flip(0),b[:3]-c[n:,2*n:],
         b-d[:,n:],d-ref[:,high+ie],b-e[n:],b-e[:n].flip(0)]
    mx=[float(x.abs().max()) for x in err]
    assert max(mx)<2e-4
    return dict(errors=mx,strict_higher=int((ref.max(1).values>ref[:,ie].diag()).sum()),pairs=n,tol=2e-4)


def official(k):
    ranks,ys,ls,split,rows=_locked
    it=metrics.metric_batches(zip(ranks[k],ys),ls,0 if split=='1' else 200,100 if split=='1' else 200,1)
    kd=100*t.cat(list(it)).double()
    err=float((kd-rows[k][:,[int(split)-1,int(split)+1]]).abs().max())
    assert err<.001
    return dict(n=len(ys),mean=kd.mean(0).tolist(),err=err)


def replay(j,rows,ranks,L,Y):
    global _locked
    assert all(len(v)==len(Y) for v in ranks.values())
    _locked=(ranks,Y.cpu(),L.cpu(),j,rows)
    try:
        with mp.get_context('fork').Pool(processes=min(len(ranks),9)) as pool:
            return dict(zip(ranks,pool.map(official,list(ranks))))
    finally:
        _locked=None
