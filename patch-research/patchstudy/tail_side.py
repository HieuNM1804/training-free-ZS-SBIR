"""Factorial contributions at the same positives. FP grouping is post-ranking only."""
from direct_core import features,post,labels,init,save,t,np,verified,interval,independent
from ranking_depth import metrics,measure
from tail_identity import mapping,K
from gallery import paths
import multiprocessing as mp
import time


def sp(x):
    vals,ix=x.sort(dim=1,descending=True,stable=True)
    return t.zeros_like(x).scatter_(1,ix[:,:K],vals[:,:K])


def part(q,p,p0,idx):
    e=q@p0.T
    k=q@p.T
    h=sp(q)
    r=h@p.T-h@p0.T
    a=q[:,idx]@(p[:,idx]-p0[:,idx]).T
    return dict(E=e,A=e+r,B=k-r,p376=k,randomA=e+a,randomB=k-a)


def metrics_at(s,L,Y,kd):
    # Reuse ranking evaluation, scatter per-positive values back to photo identity.
    a,r=measure(s,L,Y,kd)
    order=s.argsort(dim=1,descending=True,stable=True)
    hit=(L[order]==Y[:,None])
    c=hit.cumsum(1)
    x=c.double()*100/t.arange(1,len(L)+1,device=s.device)
    pr=t.empty_like(x).scatter_(1,order,x)
    return a,r,pr


def components(e,a,b,k):
    return ((a-e)+(k-b))/2,((b-e)+(k-a))/2,k-e


def same_photo(scores,prec,high,random,valid):
    n=valid.sum(1)
    def reduce(x):
        val=(valid*x).sum(1)
        def means(m):
            pre=x.gather(1,m).sum(1)
            return pre/100,(val-pre)/(n-100)
        return t.stack([*means(high),*means(random)],1)
    logs={k:v.log() for k,v in scores.items()}
    out=[]
    for block in (prec,logs):
        for choice in (('A','B'),('randomA','randomB')):
            fields=components(block['E'],block[choice[0]],block[choice[1]],block['p376'])
            out.extend([reduce(x) for x in fields])
    return t.stack(out,2)


def summary(arr,y,keep):
    m=arr[keep]
    label=y[keep]
    first,rest,r1,r2=m.transpose(1,0,2)
    d={}
    for key,x in [('first',first),('rest',rest),('gap',rest-first),('random_gap',r2-r1),
                  ('net',rest-first-r2+r1)]:
        d[key]=[interval(x[:,i],label) for i in (0,1,2,3,4,6,7,8)]
        d[key+'_a_b']=interval(x[:,0]-x[:,1],label)
    return dict(n=len(label),classes=len(np.unique(label)),effects=d)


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
    idx=t.tensor(np.random.default_rng(42).permutation(len(T))[:K],device=T.device)
    checks={}
    for key in ('E','A','B','p376'):
        def score(x,y):
            p=post(y.double(),T)
            return part(post(x.double(),T),p,mapping(p,'expected'),idx)[key]
        checks[key]=independent(score,Q,B)['max_abs']
        assert max(checks[key])<1e-10
    names,L,Y,pi=labels(j)
    ys,ls,split=Y.cpu(),L.cpu(),j
    y=ys.numpy()
    p=post(B[pi].double(),T)
    p0=t.empty_like(p)
    for i in range(0,len(p),256):
        p0[i:i+256]=mapping(p[i:i+256],'expected')
    rows={}
    ranks={k:t.empty(len(Q),len(B),dtype=t.float32) for k in ('E','A','B','p376')}
    samples={'':[],'two_':[]}
    rng=t.Generator(device=T.device).manual_seed(42)
    errs=[]
    for i in range(0,len(Q),320):
        sl=slice(i,i+320)
        q=post(Q[sl].double(),T)
        fp=(F[sl]@H.T)[:,pi]
        rows.setdefault('fp',[]).append(measure(fp,L,Y[sl],False)[0])
        # The same per-image ranks are evaluated before FP and labels select groups.
        batches={}
        for tag,u in [('',q),('two_',(q+post(aug[sl].double(),T))/2)]:
            s=part(u,p,p0,idx)
            assert all(x.min()>0 for x in s.values())
            errs.append((s['A']+s['B']-s['E']-s['p376']).abs().max())
            prec={}
            for k,v in s.items():
                a,r,prec[k]=metrics_at(v,L,Y[sl],tag+k in ranks)
                rows.setdefault(tag+k,[]).append(a)
                if r is not None:ranks[tag+k][sl]=r
            batches[tag]=(s,prec)
        valid=Y[sl,None]==L[None]
        high=fp.masked_fill(~valid,-t.inf).argsort(dim=1,descending=True,stable=True)[:,:100]
        random=t.rand(fp.shape,generator=rng,device=fp.device).masked_fill(~valid,-t.inf).topk(100,1).indices
        n=valid.sum(1)
        for tag,(s,prec) in batches.items():
            val=same_photo(s,prec,high,random,valid)
            ap_delta=(rows[tag+'p376'][-1][:,0]-rows[tag+'E'][-1][:,0]).to(T.device)
            errs.append(((100*val[:,0,2]+(n-100)*val[:,1,2])/n-ap_delta).abs().max())
            samples[tag].append(val.cpu())
    rows={k:t.cat(v) for k,v in rows.items()}
    checks['sum_error']=float(t.stack(errs).max())
    assert checks['sum_error']<1e-8
    print('scored',j,{k:np.round(v.mean(0).numpy()[:2],3).tolist() for k,v in rows.items()})
    with mp.get_context('fork').Pool(processes=4) as pool:
        kd=dict(zip(ranks,pool.map(official,list(ranks))))
    ranks.clear()
    shared=set(paths('sketchy_1')[0])&set(paths('sketchy_2')[0])
    unique=np.array([k not in shared for k in names])[y]
    out=dict(hashes=hashes,metrics={k:v.mean(0).tolist() for k,v in rows.items()},kd=kd,
             device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),check=checks,workers=4)
    for k,vs in samples.items():
        x=t.cat(vs).numpy()
        result=dict(all=summary(x,y,y>=0),unique=summary(x,y,unique))
        a,b,total=components(*[rows[k+name].numpy() for name in ('E','A','B','p376')])
        result['map']={tag:[interval(x[:,c],y) for c in (0,1,2,3,4,5,8,9)] for tag,x in
                          [('A',a),('B',b),('total',total),('A-B',a-b)]}
        out[k+'positive']=result
        print(k,j,'rest-first',result['all']['effects']['gap'][:3])
    out['seconds']=time.monotonic()-start
    save('tail_side',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
