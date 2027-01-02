"""A label-only ceiling on fixing orders of near pairs. Neither labels nor ranks modify any predictor."""
from name_exchange import freeze,load,cv2
from direct_core import init,save,labels,interval,verified,t,np
from direct_verify import replay
from ranking_depth import measure
from proposal_bounds import prefix
from pathlib import Path
import itertools,time,json,math


RATIOS=(math.exp(.01),1.1,1.25,1.5,2.,4.,8.,16.)


def limits(s,hit,width,k):
    # Preserve every pair separated by more than width in log score.
    # Put positives first at the upper boundary and last at the lower boundary.
    early=t.where(hit,t.nextafter(s+width,t.full_like(s,t.inf)),s)
    late=t.where(hit,t.nextafter(s-width,t.full_like(s,-t.inf)),s)
    def sorted_hits(z):
        order=z.argsort(dim=1,descending=True,stable=True)
        return hit.gather(1,order[:,:k])
    a=sorted_hits(early)
    cs=a.cumsum(1,dtype=t.int32)
    high=cs[:,-1]
    easy=(a*cs/t.arange(1,k+1,device=s.device,dtype=t.float64)).sum(1)*100/high.clamp(min=1)
    b=easy
    low=high
    if k<s.shape[1]:
        low=sorted_hits(late).sum(1)
        assert (low<=high).all()
        b=prefix(a,low,k)
    return t.stack([easy,b,low,high],1)


def exhaust():
    # Enumerate all allowed orders, including exact threshold ties, independently of prefix().
    patterns=np.array(list(itertools.product(range(2),repeat=5))[1:-1],bool)
    perm=np.array(list(itertools.permutations(range(5))))
    labels=patterns[:,perm]
    c=labels.cumsum(2)
    orders=(c*labels/np.arange(1,6)).cumsum(2)*100/c.clip(min=1)
    tests=0
    error=0.
    for s in itertools.combinations_with_replacement(range(4),5):
        x=np.array(s)[[2,4,0,3,1]]
        z=x[perm]
        for d in (0,1,2):
            allowed=((z-np.minimum.accumulate(z,axis=1))<=d).all(1)
            best=orders[:,allowed].max(1)
            for k in range(1,6):
                out=limits(t.tensor(x,dtype=t.double)[None],t.tensor(patterns),d,k).numpy()
                error=max(error,float(abs(best[:,k-1]-out[:,1]).max()))
                tests+=len(patterns)*int(allowed.sum())
    assert error<1.e-9,error
    return dict(rankings_times_cutoffs=tests,max_abs=error)


def audit(scores,L,Y,pi,j):
    k=len(L) if j=='1' else 200
    parts=[]
    for w,y in zip(scores.split(256),Y.split(256)):
        log=w[:,pi].log()
        assert log.isfinite().all()
        h=L[None]==y[:,None]
        parts.append(t.stack([limits(log,h,d,k) for d in [0.,.01]+list(map(math.log,RATIOS[1:]))],1).cpu())
    a=t.cat(parts).numpy()
    assert np.diff(a[:,:,1],axis=1).min()>-1.e-8
    return a


@t.inference_mode()
def run(j,v,tests):
    start=time.monotonic()
    p,q,top,s,sha,check=freeze(j,v)
    del p,q,top
    print(j,'frozen',flush=True)
    old='name_exchange_'+j+'.json'
    sha[old]=verified((old,'name_exchange'))
    prev=json.loads(Path(old).read_bytes())
    assert check['score_hash']==prev['check']['score_hash']
    names,L,Y,pi=labels(j)
    y=Y.cpu().numpy()
    col=int(j)-1
    rows,ranks={},{}
    for k,w in s.items():
        parts=[measure(b[:,pi],L,z,True) for b,z in zip(w.split(384),Y.split(384))]
        rows[k],ranks[k]=[t.cat(r) for r in zip(*parts)]
    nums={k:v[:,[col,col+2,4,5,11]].numpy() for k,v in rows.items()}
    mean={k:v.mean(0).tolist() for k,v in nums.items()}
    for k in mean:
        assert abs(np.subtract(mean[k],prev['metrics'][k+'_base'])).max()<1.e-7
    result={}
    for k,w in s.items():
        z=audit(w,L,Y,pi,j)
        a=nums[k][:,0]
        assert ((z[:,:,1]-a[:,None])>=-1.e-8).all()
        blank=nums[k][:,2]>0
        data={}
        for r,item in zip((1.,)+RATIOS,z.transpose(1,0,2)):
            fixed,bound,low,high=item.T
            gain=bound-a
            data[str(r)]=dict(upper=float(bound.mean()),early=float(fixed.mean()),
                delta=interval(gain,y),over_raw=interval(bound-nums['raw'][:,0],y),
                by5=int((gain>=5).sum()),blank_gain=interval(gain*blank,y),
                blanks=int(blank.sum()),still_blank=int((high==0).sum()) if j=='2' else None,
                count_varies=int((low!=high).sum()))
        result[k]=data
        print(j,k,'gain',{round(float(a),4):round(d['delta'][0],4) for a,d in data.items()},flush=True)
    kd=replay(j,rows,ranks,L,Y)
    save('gap_bound',j,dict(metrics=mean,diagnostic_only=result,check=check,exhaustive=tests,
         kd=kd,inputs=sha,seconds=time.monotonic()-start,workers=len(rows),
         device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    tests=exhaust()
    print(tests,flush=True)
    model=load()
    for j in '12':run(j,model,tests)
    print('DONE')
