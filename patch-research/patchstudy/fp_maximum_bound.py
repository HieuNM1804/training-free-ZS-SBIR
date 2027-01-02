"""This file is a label-based evaluation of a continuum. It does not select a model."""
from fp_mirror_max import freeze,load,Readouts
from direct_core import init,save,labels,interval,verified,t,np
from direct_verify import replay
from ranking_depth import measure
from proposal_bounds import prefix,small
from pathlib import Path
import time,json

COUNT=64


def curve_bound(h,L,lo,hi,j):
    # All rankings in the interval are dominated in cumulative hits by this relaxed list.
    def order(s):
        return s.argsort(dim=1,descending=True,stable=True)
    ranked=order(t.where(h,hi,lo))
    if j=='1':
        a=h.gather(1,ranked)
        c=a.cumsum(1,dtype=t.int32)
        g=(a*c)/t.arange(1,len(L)+1,dtype=t.float64,device=h.device)
        return g.sum(1)*100/c[:,-1]
    best=h.gather(1,ranked[:,:200])
    worst=h.gather(1,order(t.where(h,lo,hi))[:,:200])
    w=worst.sum(1)
    assert (w<=best.sum(1)).all()
    return prefix(best,w,200)


def bound(j,base,upper,pi,L,Y):
    outs=[]
    for i in range(0,len(Y),128):
        sl=slice(i,i+128)
        a=base[sl][:,pi].double()
        b=upper[sl][:,pi].double()
        assert (a<=b).all()
        p=(Y[sl,None]==L[None])
        parts=[curve_bound(p,L,a,b,j)]
        step=(b-a)/COUNT
        lo=a
        for z in range(1,COUNT+1):
            hi=a+step*z
            assert (lo<=hi).all()
            parts.append(curve_bound(p,L,lo,hi,j))
            lo=hi
        assert t.equal(hi,b)
        outs.append(t.stack(parts,1).cpu().numpy())
        if (i+128)%4096==0:print(j,'bounded',i+128,flush=True)
    return np.concatenate(outs)


def shared(v,y,base):
    # Recompute the supremum separately in every resampled collection of classes.
    _,idx=np.unique(y,return_inverse=True)
    k=idx.max()+1
    w=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000)
    block=np.zeros((k,v.shape[1]))
    np.add.at(block,idx,v-base[:,None])
    b=(w@block).max(1)/(w@np.bincount(idx))
    return [float(v.mean(0).max()-base.mean()),*np.quantile(b,[.025,.975]).tolist()]


@t.inference_mode()
def run(j,v,check):
    start=time.monotonic()
    sha,ck,z=freeze(j,v)
    cols=('fp','both','M')
    z={k:z[k] for k in cols}
    prev='fp_mirror_max_'+j+'.json'
    sha[prev]=verified((prev,'fp_mirror_max'))
    archive=json.loads(Path(prev).read_bytes())
    assert all(ck['hash'][k]==archive['check']['hash'][k] for k in cols)
    names,L,Y,pi=labels(j)
    y=Y.cpu().numpy()
    z['half']=(z['both'].double()+z['M'].double())*.5
    col=int(j)-1
    rows,ranks={},{}
    for k,s in z.items():
        tmp=[measure(x[:,pi],L,tgt,True) for x,tgt in zip(s.split(384),Y.split(384))]
        rows[k],ranks[k]=[t.cat(r) for r in zip(*tmp)]
    a={k:r[:,[col,col+2,4,5,11]].numpy() for k,r in rows.items()}
    means={k:r.mean(0).tolist() for k,r in a.items()}
    print(j,'checks',{k:round(u[0],4) for k,u in means.items()},flush=True)
    ck['old_error']=max(abs(np.subtract(means[k],archive['metrics'][k])).max() for k in cols)
    assert ck['old_error']<1e-7
    matrix=bound(j,z['both'],z['M'],pi,L,Y)
    free=matrix[:,0]
    inner=matrix[:,1:]
    assert np.all(inner[:,0]+1e-8>=a['both'][:,0])
    assert np.all(inner[:,-1]+1e-8>=a['M'][:,0])
    assert np.all(inner[:,31]+1e-8>=a['half'][:,0])
    assert np.all(inner[:,32]+1e-8>=a['half'][:,0])
    assert np.all(free+1e-8>=inner.max(1))
    totals=dict(shared=float(inner.mean(0).max()),per_query=float(inner.max(1).mean()),
                free=float(free.mean()))
    effects={}
    for k in ('fp','both'):
        ref=a[k][:,0]
        effects[k]=dict(shared=shared(inner,y,ref),per_query=interval(inner.max(1)-ref,y),
                         free=interval(free-ref,y),half=interval(a['half'][:,0]-ref,y),
                         M=interval(a['M'][:,0]-ref,y))
    print(j,'upper',totals,'over fp',effects['fp']['shared'],flush=True)
    kd=replay(j,rows,ranks,L,Y)
    save('fp_maximum_bound',j,dict(metrics=means,oracle_only=totals,effects=effects,bins=COUNT,
         mean_bounds=inner.mean(0).tolist(),exhaustive=check,kd=kd,check=ck,inputs=sha,
         seconds=time.monotonic()-start,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    check=small()
    print('checked',check,flush=True)
    v=Readouts(load())
    for j in '12':run(j,v,check)
    print('DONE')
