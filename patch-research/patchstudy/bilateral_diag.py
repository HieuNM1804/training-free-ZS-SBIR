"""Post-ranking diagnostic only. No outcome information enters any image or pair descriptor."""
from bilateral_bank import *


def avg(x,mask):
    return (x*mask).sum(1)/mask.sum(1)


def describe(q,g):
    f,x,u,a=q
    h,z,v,b=g
    dots=raw_affinity(x,z)
    fp=(f*h).sum(1)
    # Positive means that deleting the location reduces pair cosine.
    dx=(u.neg()+f[:,None])@h[:,:,None]
    dz=(v.neg()+h[:,None])@f[:,:,None]
    d=dict(fp=fp)
    for prefix,A in [('',dots),('centered_',center2(dots))]:
        R=A.argmax(-1)
        L=A.argmax(-2)
        idx=t.arange(49,device=f.device)
        matched=L.gather(1,R)==idx
        d[prefix+'mutual']=matched.sum(1)
        for side,ids,mut,mass,change in [
            ('photo',R,R.gather(1,L)==idx,b,dz.squeeze(2)),
            ('sketch',L,matched,a,dx.squeeze(2))]:
            count=t.zeros_like(mass).scatter_add_(1,ids,t.ones_like(mass))
            top=count==count.amax(1,True)
            key=prefix+side+'_'
            d[key+'distinct']=(count>0).sum(1)
            d[key+'max_votes']=count.amax(1)
            d[key+'top_attention_pct']=100*avg(mass,top)
            d[key+'top_is_mutual_pct']=100*avg(mut.float(),top)
            d[key+'top_drop']=1000*avg(change,top)
            d[key+'mutual_drop']=1000*avg(change,mut)
            if not prefix:
                d[key+'avg_drop']=1000*change.mean(1)
                d[key+'attention_drop']=1000*avg(change,mass==mass.amax(1,True))
                d[key+'avg_abs_drop']=1000*change.abs().mean(1)
        d[prefix+'sketch_to_photo_max']=A.amax(-1).mean(1)
        d[prefix+'photo_to_sketch_max']=A.amax(-2).mean(1)
    return list(d),t.stack(list(d.values()),1)


def collapse(z,idx,n):
    # idx is grouped by query. Prefix sums avoid nondeterministic floating point scatter.
    counts=t.bincount(idx,minlength=n)
    end=counts.cumsum(0)
    val=t.cat([t.zeros_like(z[:1]),z.double().cumsum(0)])
    return (val[end]-val[end-counts])/counts.clamp_min(1)[:,None]


def summarize(q,g,rank,hit,y,left,right):
    n=len(hit)
    before=hit[:,left:right-1]
    after=hit[:,left+1:right]
    keep=(before&~after).any(1)&(after&~before).any(1)
    ix,col=t.where((before!=after)&keep[:,None])
    ok=before[ix,col]
    pos=rank[ix,col+left+(~ok).long()]
    neg=rank[ix,col+left+ok.long()]
    def process(index):
        pieces=[]
        for i,k in zip(ix.split(2048),index.split(2048)):
            keys,w=describe(select(q,i),select(g,k))
            pieces.append(w)
        return keys,t.cat(pieces)
    keys,p=process(pos)
    _,r=process(neg)
    assert t.isfinite(p).all() and t.isfinite(r).all()
    def balanced(a):
        return ((collapse(a[ok],ix[ok],n)+collapse(a[~ok],ix[~ok],n))[keep]/2).cpu().numpy()
    correct=balanced((p>r).float()*100+(p==r).float()*50)
    means=t.stack([p,r,(p==r).float()*100],2)
    means=balanced(means.flatten(1)).reshape(-1,len(keys),3)
    cl=y[keep].cpu().numpy()
    results={}
    for i,key in enumerate(keys):
        a,b,tie=means[:,i].mean(0)
        results[key]=dict(positive=a,negative=b,tie_pct=tie,win_pct=interval(correct[:,i],cl),
                          difference=interval(means[:,i,0]-means[:,i,1],cl))
    print(left,right,len(ix),len(cl),{k:results[k]['win_pct'] for k in ('photo_distinct','sketch_distinct','mutual','centered_mutual')},flush=True)
    return dict(range=[left+1,right],queries=len(cl),excluded=n-len(cl),classes=len(np.unique(cl)),pairs=len(ix),
        positive_first=int(ok.sum()),negative_first=int((~ok).sum()),metrics=results)


def run(j,m):
    start=time.monotonic()
    q,g,sha,prev=load_bank(j)
    ck=check_bank(j,m,q,g)
    print(j,'features validated',ck,flush=True)
    _,rank,hit,y=fp_order(j,q[0],g[0],prev)
    reports={str(lo+1):summarize(q,g,rank,hit,y,lo,hi) for lo,hi in [(0,200),(200,1000)]}
    save('bilateral_diag',j,dict(seed=42,inputs=sha,check=ck,reports=reports,device=t.cuda.get_device_name(),
        seconds=time.monotonic()-start,peak=t.cuda.max_memory_allocated(),drop_scale=1000,bootstrap_by_class=10000))


if __name__=='__main__':main(run)
