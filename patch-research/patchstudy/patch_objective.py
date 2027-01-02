"""Identify the information a patch selector would need. Ground truth only in diagnostics."""
from shared_rival_limit import reference,score_selections
from stable_terms import *
from pair_language import shots,grade,deltas,record,main


def evaluate(j,x,H,L,Y):
    # AUC counts concordant pairs with deterministic tie order.
    n=len(H)
    rng=t.arange(1,n+1,device=H.device,dtype=t.float64)
    results=[]
    checks=[]
    for i in range(0,len(x),48):
        v=x[i:i+48].flatten(0,1)@H.T
        y=Y[i:i+48].repeat_interleave(50)
        order=v.argsort(dim=1,descending=True,stable=True)
        hit=L[order]==y[:,None]
        c=hit.cumsum(1,dtype=t.int32)
        auc=((~hit)*c).sum(1).double()/((n-c[:,-1])*c[:,-1])
        col=200 if j=='2' else n
        ap=(hit[:,:col]*c[:,:col]/rng[:col]).sum(1)/c[:,col-1].clamp_min(1)
        if i==0:
            for u in range(5):
                pos=t.where(hit[u])[0]
                neg=t.where(~hit[u])[0]
                err=float(abs((pos[:,None]<neg[None]).double().mean()-auc[u]))
                assert err<1.e-12
                checks.append(err)
        results.append(t.stack([auc,ap],1).view(-1,50,2))
    return t.cat(results),checks


def centers(x,h,lab,Y,seed,src,sub):
    n=int(lab.max())+1
    out=t.stack([h[lab==i].double().sum(0) for i in range(n)])
    count=t.bincount(lab)
    pos=out[Y]/count[Y,None]
    neg=(out.sum(0)-out[Y])/(len(h)-count[Y,None])
    # Each side is measured on the same ordered table. Skip the source ID for single photos.
    rng=np.random.default_rng(seed)
    own=t.empty_like(Y)
    for i in range(n):
        ix=t.where(Y==i)[0]
        group=t.where(lab==i)[0]
        k=group[t.as_tensor(rng.integers(len(group),size=len(ix)),device=Y.device)]
        while True:
            skip=sub[k]==src[ix]
            if not skip.any():break
            k[skip]=group[t.as_tensor(rng.integers(len(group),size=int(skip.sum())),device=Y.device)]
        own[ix]=k
    assert (lab[own]==Y).all() and (src!=sub[own]).all()
    def pick(v):
        return (x.double()@v[:,:,None]).squeeze(-1).argmax(1)
    return dict(positive=pick(pos),avoid=pick(-neg),contrast=pick(pos-neg),single=pick(h[own].double()))


def report(sets,y,mask):
    def arr(key):
        return ((sets[0][key]+sets[1][key])*.5)[mask]
    a={k:arr(k) for k in sets[0]}
    n=y[mask]
    d={k:deltas(v-a['fp'],n) for k,v in a.items() if k!='fp'}
    diff={k:interval(a['ap'][:,0]-v[:,0],n) for k,v in a.items() if k!='ap'}
    pieces={u+'_minus_'+v:interval(a[u][:,0]-a[v][:,0],n) for u,v in [
        ('contrast','positive'),('contrast','avoid'),('all_auc','contrast'),
        ('contrast','name'),('positive','single'),('positive','name')]}
    return dict(n=len(n),classes=len(np.unique(n)),metrics={k:v.mean(0).tolist() for k,v in a.items()},
                vs_fp=d,ap_gap=diff,paired=pieces)


def run(j,m):
    start=time.monotonic()
    f,h,Q,B,T,V,sha=features(j)
    prev=earlier(j,sha,'write_covariance')
    split=earlier(j,sha,'tail_specificity')
    T=T.double()
    s=reference(f,Q,None,h,B,T)
    check=shots(j,m,reference,s,T)
    # All 49 patch score lines are independent of the set of candidates.
    x=V.cuda()
    def patch_score(u,a,v,b,c,d):
        r=t.cat([u[:,None],v],1)@b.T
        return {str(k):v for k,v in enumerate(r.unbind(1))}
    ids=np.linspace(0,len(x)-1,8,dtype=int).tolist()
    sample=x[ids]@h.T
    # Use flat indexing for the selected rows while avoiding a full Qx49xG buffer.
    class Ref:
        def __init__(self,k):self.k=k
        def __getitem__(self,index):
            assert index==ids
            return sample[:,self.k]
    pixel=shots(j,m,patch_score,{str(k):Ref(k) for k in range(50)},T)
    check['patch_max_abs']=max(pixel['max_abs'].values())
    names,L,Y,pi=labels(j)
    rows,ranks,metrics,maps,_,_=grade(j,s)
    for k in metrics:assert abs(np.subtract(metrics[k],prev['metrics'][k])).max()<1.e-6
    _,files,gl,qs,_=paths('sketchy_'+j)
    folds,info=partition(j,files,gl.numpy(),pi)
    assert info==split['partition']
    lab=gl.cuda()
    ids,sha['evaluation_names']=tags(names,T.device)
    named=ids[Y]>=0
    text=T[ids[Y].clamp_min(0)]-T.mean(0)
    read=(x.double()@text[:,:,None]).squeeze(-1).argmax(1)
    read[~named]=0
    lookup={(p.parent.name,p.stem):k for k,p in enumerate(files)}
    source=t.tensor([lookup[p.parent.name,p.stem.rsplit('-',1)[0]] for p in qs],device=Y.device)
    assert t.equal(lab[source],Y)
    sets=[]
    checks=[]
    for i,sub in enumerate(folds):
        labels_a=lab[sub]
        extra=centers(x,h[sub],labels_a,Y,42,source,sub)
        vals,ck=evaluate(j,x,h[sub],labels_a,Y)
        choice=dict(fp=t.zeros_like(Y),p376=None,**extra,name=read,
                    all_auc=vals[:,:,0].argmax(1),ap=vals[:,:,1].argmax(1))
        print(j,i,'selected',list(choice),flush=True)
        other=folds[1-i]
        scores,kd=score_selections(j,x,choice,h[other],lab[other],Y,s['p376'][:,other])
        sets.append(scores)
        checks.append(dict(explicit=ck,kd=kd))
        print(j,i,'held',[(k,round(v[:,0].mean(),3)) for k,v in scores.items()],flush=True)
    cl=Y.cpu().numpy()
    hard=(maps['fp'][:,0]<50)&(maps['p376'][:,0]<50)
    result={k:report(sets,cl,a) for k,a in [('all',cl>=0),('mapped',named.cpu().numpy()),('both_under50',hard)]}
    old=earlier(j,sha,'shared_rival_limit')
    for k in ('ap','fp','p376'):
        a=old['diagnostic_only']['all']['metrics'][k]
        assert abs(np.subtract(a,result['all']['metrics'][k])).max()<1.e-6
    print(j,'heldout',[(k,round(v[0],3)) for k,v in result['all']['metrics'].items()],flush=True)
    record('patch_objective',j,sha,check,metrics,rows,ranks,L,Y,start,diagnostic_only=result,partition=info,
           fold_kd=checks,bootstrap_by_class=10000)


if __name__=='__main__':main(run)
