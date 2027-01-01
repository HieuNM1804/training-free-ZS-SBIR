"""Necessary Lipschitz correction sizes on fixed, already scored retrieval errors."""
from direct_core import features,labels,post,evaluate,init,save,t,np,interval
from scipy.stats import hypergeom
from second_order import compare,basis


def lower(k,f,good,m,slow):
    # i indexes positive photos. j indexes negatives.
    # For any mth retrieved positive there can be <= 200-m earlier negatives.
    d=k[~good][None,:]-k[good][:,None]
    v=f[good][:,None]-f[~good][None,:]
    ratios=t.where(d>0,t.where(v>0,d/v,t.inf),0.)
    cutoff=201-m
    must=ratios.topk(cutoff,dim=1).values[:,-1]
    out=must.topk(m,largest=False).values[-1]
    if slow:
        ref=ratios.sort(1,descending=True).values[:,cutoff-1].sort().values[m-1]
        assert ref==out
    return out


def quantile(x,y):
    labels,c=np.unique(y,return_inverse=True)
    w=np.random.default_rng(42).multinomial(len(labels),np.ones(len(labels))/len(labels),10000)
    order=np.argsort(x)
    z=x[order]
    cum=np.cumsum(w[:,c[order]],axis=1)
    med=z[(2*cum>=cum[:,[-1]]).argmax(1)]
    return dict(p=np.quantile(x,[0,.1,.25,.5,.75,.9,1.]).tolist(),
                median_lower=[float(z[(len(z)-1)//2]),*np.quantile(med,[.025,.975]).tolist()])


def audit(k,f,L,Y,mask,cut,reverse,rows,scales):
    ids=t.tensor(np.flatnonzero(mask),device=Y.device)
    y=Y.cpu().numpy()[mask]
    values=[]
    for i,u in enumerate(ids):
        same=L==Y[u]
        a,b=k[i],f[i]
        m=int(cut[int(u)])+1
        val=lower(b,a,same,m,i<3) if reverse else lower(a,b,same,m,i<3)
        values.append(val)
    z=t.stack(values).cpu().numpy()
    assert np.isfinite(z).all() and (z>0).all()
    q=1/z if reverse else z
    info=quantile(q,y)
    info.update(n=int(mask.sum()),classes=len(np.unique(y)))
    for key,s in scales.items():
        maybe=q>=s if reverse else q<=s
        true=rows[key][mask,4]>cut[mask]
        assert not (true&~maybe).any()
        info[key]=dict(possible=int(maybe.sum()),actual=int(true.sum()),any=int((rows[key][mask,4]>0).sum()),
                       possible_pct=interval(maybe*100.,y),actual_pct=interval(true*100.,y))
    return q,info


@t.inference_mode()
def run(j):
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    _,scale=basis(T)
    scales={'dict':float(scale),'sphere':90**2/512}
    names,L,Y,pi=labels(j)
    P=post(B.double(),T)
    K=t.empty((len(Y),len(L)),device=T.device,dtype=t.float64)
    A=t.empty_like(K)
    rows={}
    target=t.bincount(L).cpu().numpy()
    cut=hypergeom.ppf(.95,len(L),target,200)[Y.cpu().numpy()].astype(int)
    for i in range(0,len(Y),512):
        sl=slice(i,i+512)
        k=(post(Q[sl].double(),T)@P.T).log()[:,pi]
        f=(F[sl]@H.T)[:,pi].double()
        K[sl]=k
        A[sl]=f
        scores=dict(p376=k,fp=f)
        for key,s in scales.items():scores[key]=k+s*f
        for key,s in scores.items():
            rows.setdefault(key,[]).append(evaluate(s,L,Y[sl],j).cpu())
    a={k:t.cat(v).double().numpy() for k,v in rows.items()}
    cmp=compare(a,Y.cpu().numpy(),'sphere')
    h=a['p376'][:,4]
    r=a['fp'][:,4]
    lmask=(r>cut)&(h==0)
    umask=(h>cut)&(r==0)
    lo,p=audit(K[lmask],A[lmask],L,Y,lmask,cut,False,a,scales)
    hi,q=audit(K[umask],A[umask],L,Y,umask,cut,True,a,scales)
    assert [len(lo),len(hi)]==([217,51] if j=='1' else [161,91])
    lower_half=np.sort(lo)[(len(lo)-1)//2]
    upper_half=np.sort(hi)[-((len(hi)+1)//2)]
    every=np.unique(np.r_[lo,hi])
    ratios=np.minimum((lo[:,None]<=every).mean(0),(hi[:,None]>=every).mean(0))
    cap=float(ratios.max())
    assert (cap>=.5)==(lower_half<=upper_half)
    transitions={k:dict(new_strong=int(((h==0)&(row[:,4]>cut)).sum()),
        lost_strong=int(((h>cut)&(row[:,4]==0)).sum()),lost=int(((h>0)&(row[:,4]==0)).sum()),
        any=int(((h==0)&(row[:,4]>0)).sum())) for k,row in a.items()}
    print(j,lower_half,upper_half,cap,{k:round(v[0],3) for k,v in cmp['metrics'].items()},transitions)
    cmp.update(low=p,high=q,fraction_ceiling=cap,half_lo=float(lower_half),half_hi=float(upper_half),
               inputs=hashes,transitions=transitions,scales=scales,device=t.cuda.get_device_name(),
               peak=t.cuda.max_memory_allocated(),ordered_lower=np.sort(lo).tolist(),ordered_upper=np.sort(hi).tolist())
    save('conflict_bounds',j,cmp)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
