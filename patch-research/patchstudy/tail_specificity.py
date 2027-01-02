"""Post-hoc checks of weak terms. No class-dependent quantity is a retrieval feature."""
from stable_terms import *
from direct_ablation import record,grade,main
from pair_language import shots


def score(f,Q,v,h,B,T):
    p=post(B.double(),T)
    return dict(fp=f@h.T,p376=t.cat([post(x.double(),T)@p.T for x in Q.split(256)]))


def votes(w,good,ids):
    # All mapped target names are excluded from both the count and its class denominator.
    keep=good.clone()
    keep[:,ids[ids>=0]]=False
    support=keep.sum(1)
    assert support.min()>0
    def cast(index):
        n=t.stack([line[index].sum(1) for line in keep],1)
        return n.double()/support[None],n
    return cast(w[:,:32]),cast(w[:,32:]),support


def assess(votes_a,votes_b,Y):
    (a,_),_,_=votes_a
    (b,_),(c,n),_=votes_b
    idx=t.arange(len(Y),device=Y.device)
    m=a.clone()
    m[idx,Y]=-1.
    rival=m.argmax(1)
    at=lambda x:x[idx,Y]
    alt=lambda x:x[idx,rival]
    wrong=(alt(a)>at(a))&(alt(b)>at(b))
    right=(at(c)>alt(c))
    tie=at(c)==alt(c)
    z=c.clone()
    z[idx,Y]=-1.
    wins=at(c)>z.amax(1)
    assert (right|~wins).all()
    return dict(stable=wrong,can_flip=wrong&right,can_beat_all=wrong&wins,
        tied_with_rival=wrong&tie,has_useful=(at(n)>0),any_win=wins,rival_count=alt(n),correct_count=at(n),
        has_in_stable=wrong&(at(n)>0))


def summary(data,y,ap,mask):
    cl=y[mask]
    ci=lambda x:interval(x[mask],cl)
    base=ap[mask]
    block=dict(n=len(cl),classes=len(np.unique(cl)),baseline=float(base.mean()))
    for k,v in data.items():
        pair=v.cpu().numpy()
        if pair.dtype!=bool:
            block[k]=ci(pair.mean(0))
            continue
        flag=pair.any(0)
        both=pair.all(0)
        block[k]=dict(pct=ci(100.*pair.mean(0)),union=int(flag[mask].sum()),
            both=int(both[mask].sum()),upper_union=ci(flag*(100.-ap)),
            points_all=float((flag*mask*(100.-ap)).mean()))
    wrong=data['stable'].cpu().numpy()[:,mask]
    for key in ['can_flip','can_beat_all','tied_with_rival','has_in_stable']:
        block[key]['share_stable']=float(data[key].cpu().numpy()[:,mask].sum()/wrong.sum()*100) if wrong.any() else None
    return block


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    prior=earlier(j,sha,'write_covariance')
    split=earlier(j,sha,'stable_terms')
    T=T.double()
    s=score(f,Q,None,h,B,T)
    ck=shots(j,m,score,s,T)
    w=prefix(Q,T)
    p=post(B.double(),T)
    names,L,Y,pi=labels(j)
    rows,ranks,metrics,maps,_,_=grade(j,s)
    s.clear()
    for k in metrics:assert np.max(abs(np.subtract(metrics[k],prior['metrics'][k])))<1.e-6
    _,files,gl,_,_=paths('sketchy_'+j)
    folds,info=partition(j,files,gl.numpy(),pi)
    assert info==split['partition']
    c=int(j)-1
    tables=[]
    checks=[]
    for sub in folds:
        v=p[sub].T
        gt=gl.cuda()[sub]
        order=t.cat([x.argsort(dim=1,descending=True,stable=True).int() for x in v.split(512)])
        u=all_ap(order,gt,len(names),c)
        checks.append(check_words(order,u,gt,c))
        # P@200 on both splits, independently checked on all words against direct hit counting.
        prec=t.zeros(len(u),len(names),device=p.device,dtype=t.long)
        prec.scatter_add_(1,gt[order[:,:200].long()],t.ones_like(order[:,:200],dtype=t.long))
        assert (prec.sum(1)==200).all()
        if c:assert abs(prec.double()/2-u[:,:,1]).max()<1.e-9
        tables.append(((u[:,:,0]>=50).T,(prec>=100).T))
        del v,order
    ids,sha['evaluation_names']=tags(names,T.device)
    target=ids[Y]
    low=((target>=0)&(w[:,:32]!=target[:,None]).all(1)).cpu().numpy()
    y=Y.cpu().numpy()
    acc=maps['p376'][:,0]
    subsets=dict(all=acc>=0,after32=low,under50=acc<50,both_miss=(maps['fp'][:,2]>0)&(maps['p376'][:,2]>0))
    results={}
    for name,precision in [('ap_only',False),('joint',True)]:
        specs=[votes(w,a&b if precision else a,ids) for a,b in tables]
        z=[assess(specs[i],specs[1-i],Y) for i in range(2)]
        data={k:t.stack([v[k] for v in z]) for k in z[0]}
        r={k:summary(data,y,acc,sub) for k,sub in subsets.items()}
        r['support']=[v[-1].tolist() for v in specs]
        results[name]=r
        print(j,name,[(k,r['all'][k]['union'],r['all'][k]['upper_union']) for k in ('stable','can_flip','can_beat_all')],flush=True)
    record('tail_specificity',j,sha,ck,metrics,rows,ranks,L,Y,start,partition=info,word_kd=checks,
           diagnostic_only=results,bootstrap_by_class=10000)


if __name__=='__main__':main(run)
