"""Complete the photo word distribution with a second read from the same image."""
from direct_core import features,post,labels,init,save,t,np,verified,interval,independent
from ranking_depth import metrics
from tail_side import metrics_at
from template_retention import report
import multiprocessing as mp
import time

K=16
CHECK=('p376','test','uncapped','fp_read','mean','logmean','reverse','two')
KEYS=('p376','fp_read','test','mean','logmean','uncapped','order','spectrum','reverse','uniform','two')


def complete(b,h,key):
    if key=='reverse':return complete(h,b,'test')
    if key in ('p376','two'):return b,None
    if key=='fp_read':return h,None
    if key=='mean':return (b+h)/2,None
    if key=='logmean':
        r=(b*h).sqrt()
        return r/r.sum(1,keepdim=True),None
    val,ix=b.sort(dim=1,descending=True,stable=True)
    a,tail=ix[:,:K],ix[:,K:]
    c=val[:,K-1:K]
    mass=val[:,K:].sum(1,keepdim=True)
    if key=='uniform':return (mass/tail.shape[1]).expand_as(b).clone().scatter_(1,a,val[:,:K]),None
    u=h.clone().scatter_(1,a,-1.)
    v,order=u.sort(dim=1,descending=True,stable=True)
    v,order=v[:,:-K],order[:,:-K]
    if key=='order':return b.clone().scatter_(1,order,val[:,K:]),None
    if key=='uncapped':
        r=v*(mass/v.sum(1,keepdim=True))
        return b.clone().scatter_(1,order,r),(r>c).sum(1)
    assert key in ('test','spectrum')
    # Sorted h on the complement. First non-binding ID after clamping i leaders.
    i=t.arange(v.shape[1],device=v.device,dtype=v.dtype)[None,:]
    rem=v.flip([1]).cumsum(1).flip([1])
    bind=(mass-i*c)*v>c*rem
    n=bind.sum(1,keepdim=True)
    assert t.equal(bind,i<n) and int(n.max())<v.shape[1]
    scale=(mass-c*n)/rem.gather(1,n)
    r=t.minimum(c,scale*v)
    assert (r.sum(1,keepdim=True)-mass).abs().max()<1e-10
    dest=tail if key=='spectrum' else order
    out=b.clone().scatter_(1,dest,r)
    assert t.equal(out.gather(1,a),val[:,:K])
    return out,n.flatten()


def independence(Q,B,H,T):
    def score(x,y):
        b,h=y.double().chunk(2,1)
        return post(x.double(),T)@complete(post(b,T),post(h,T),'test')[0].T
    check=independent(score,Q,t.cat([B,H],1))
    assert max(check['max_abs'])<1e-10
    b=post(B[:51].double(),T)
    h=post(H[:51].double(),T)
    r=complete(b,h,'test')[0]
    a,ix=b.sort(dim=1,descending=True,stable=True)
    free=t.ones_like(b,dtype=t.bool).scatter_(1,ix[:,:K],False)
    cap=a[:,K-1:K]
    lo=t.zeros_like(cap)
    hi=(cap/h.min(1,keepdim=True).values).log()
    lo=-hi.abs()-100
    hi=hi.abs()+100
    for _ in range(88):
        m=(lo+hi)/2
        x=t.where(free,t.minimum(cap,h*m.exp()),b)
        above=x.sum(1,keepdim=True)>1
        hi,lo=t.where(above,m,hi),t.where(above,lo,m)
    check['bisection']=float((r-x).abs().max())
    check['identity']=float((complete(b,b,'test')[0]-b).abs().max())
    assert max(check['identity'],check['bisection'])<1e-10
    return check


def official(k):
    it=metrics.metric_batches(zip(ranks[k],ys),ls,0 if split=='1' else 200,100 if split=='1' else 200,1)
    kd=100*t.cat(list(it)).double()
    err=float((kd-rows[k][:,[int(split)-1,int(split)+1]]).abs().max())
    assert err<.001
    return dict(n=len(ys),mean=kd.mean(0).tolist(),err=err)


@t.inference_mode()
def run(j):
    global ranks,ys,ls,rows,split
    start=time.monotonic()
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    file='fill_choice'+j+'.npz'
    hashes[file]=verified((file,'fill_choice_encode'))
    with np.load(file) as f:
        aug=t.tensor(f['views'][:,1],device=T.device)
        aug=t.where(t.tensor(f['same'],device=T.device)[:,None],Q,aug)
    check=independence(Q,B,H,T)
    names,L,Y,pi=labels(j)
    ys,ls,split=Y.cpu(),L.cpu(),j
    ranks={k:t.empty(len(Q),len(B),dtype=t.float32) for k in CHECK}
    rows,parts,counts={},{},{}
    b=post(B.double(),T)
    h=post(H.double(),T)
    q=post(Q.double(),T)
    high,valid=[],[]
    def grade(key,s,sl,idx):
        a,r,pr=metrics_at(s,L,Y[sl],key in ranks)
        if key=='fp':
            valid.append(L[None]==Y[sl,None])
            high.append(s.masked_fill(~valid[-1],-t.inf).argsort(dim=1,descending=True,stable=True)[:,:100].clone())
        x=pr.gather(1,high[idx]).sum(1)
        n=valid[idx].sum(1)
        assert int(n.min())>100
        z=(pr*valid[idx]).sum(1)
        assert (z/n-a[:,0].cuda()).abs().max()<1e-8
        parts.setdefault(key,[]).append(t.stack([x/100,(z-x)/(n-100)],1).cpu())
        rows.setdefault(key,[]).append(a)
        if r is not None:ranks[key][sl]=r
    for key in KEYS:
        if key in ('p376','two','fp_read'):r=complete(b,h,key)[0]
        else:
            r=t.empty_like(b)
            ns=[]
            for i in range(0,len(b),192):
                sl=slice(i,i+192)
                r[sl],n=complete(b[sl],h[sl],key)
                if n is not None:ns.append(n)
            if ns:
                ct=t.cat(ns).cpu().numpy()
                counts[key]=[float(ct.mean()),float((ct>0).mean()),int(ct.max())]
            assert (r.sum(1)-1).abs().max()<1e-9
        for idx,i in enumerate(range(0,len(q),384)):
            sl=slice(i,i+384)
            if key=='p376':grade('fp',(F[sl]@H.T)[:,pi],sl,idx)
            x=q[sl] if key!='two' else (q[sl]+post(aug[sl].double(),T))/2
            grade(key,(x@r.T)[:,pi],sl,idx)
        print(j,key,t.cat(rows[key]).mean(0)[:2].tolist(),t.cat(parts[key]).mean(0).tolist(),round(time.monotonic()-start,2))
        del r
    out=report(j,names,rows,L,Y,check,hashes)
    rows={k:t.cat(v) for k,v in rows.items()}
    with mp.get_context('fork').Pool(processes=len(ranks)) as pool:
        out['kd']=dict(zip(ranks,pool.map(official,list(ranks))))
    ranks.clear()
    y=ys.numpy()
    parts={k:t.cat(v).numpy() for k,v in parts.items()}
    out.update(k=K,workers=len(CHECK),cap_count=counts,parts={k:v.mean(0).tolist() for k,v in parts.items()},
               part_delta={k:[interval(x,y) for x in (parts['test']-v).T] for k,v in parts.items() if k!='test'},
               seconds=time.monotonic()-start)
    save('photo_completion',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
