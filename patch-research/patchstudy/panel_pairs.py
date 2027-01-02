"""Matched evaluation only. A tested scorer receives one drawing and one photograph."""
from name_exchange import freeze,load,cv2
from direct_core import init,save,verified,t,np,labels,interval
from direct_verify import replay
from ranking_depth import measure
from gallery import C,paths,Images,data
from pathlib import Path
import hashlib,time,json,math


EDGES=(0,20,100,200)


def match_row(o,logs,cls,y,rng):
    # Higher ranks use fixed bands, lower ranks can be anywhere in the gallery.
    # Condition on the identical rival class and sketch. Draw one tetrad per margin stratum.
    a=cls[o]
    pos=np.flatnonzero(a==y)
    assert len(pos)
    good=pos[pos<200]
    bad=np.flatnonzero(a[:200]!=y)
    hard=np.array([-1,-1])
    if not len(good):
        if len(bad) and logs[pos[0]]-logs[bad[0]]>=math.log(1.25):
            hard=o[[pos[0],bad[0]]]
    picks=[]
    if not len(good) or not len(bad):return picks,hard
    assert (logs[1:]>=logs[:-1]).all()
    edge=np.searchsorted(logs,logs[:200,None]+np.log([1.25,2.]),side='left')
    posedge=np.searchsorted(pos,edge)
    for u in (0,1):
        candidates=[]
        for low,high in zip(EDGES,EDGES[1:]):
            ii=bad[(bad>=low)&(bad<high)]
            if not len(ii):continue
            b0=posedge[ii,u]
            b1=posedge[ii,1] if u==0 else len(pos)
            ii=ii[b0<b1]
            if not len(ii):continue
            jj=good[(good>=low)&(good<high)]
            if not len(jj):continue
            # For each rival prefer the first strong-ranked error within that band.
            rival,at=np.unique(a[ii],return_index=True)
            for c,b in zip(rival,ii[at]):
                if c==y:raise AssertionError
                cols=np.flatnonzero(a==c)
                lo=np.searchsorted(cols,edge[jj,u])
                hi=np.searchsorted(cols,edge[jj,1]) if u==0 else np.full(len(jj),len(cols))
                ok=np.flatnonzero(lo<hi)
                if len(ok):
                    ix=ok[0]
                    win=jj[ix]
                    lose=pos[rng.integers(posedge[b,u],posedge[b,1] if u==0 else len(pos))]
                    neg=cols[rng.integers(lo[ix],hi[ix])]
                    candidates.append((lose,b,win,neg))
        if candidates:
            r=candidates[rng.integers(len(candidates))]
            assert a[r[0]]==a[r[2]]==y and a[r[1]]==a[r[3]]!=y
            gap=logs[[r[0],r[3]]]-logs[[r[1],r[2]]]
            assert (gap>=math.log(1.25)-1.e-12).all()
            assert ((gap>=math.log(2)-1.e-12)==bool(u)).all()
            picks.append((u,*o[list(r)],*r,*gap))
    return picks,hard


def matched(j,s,y,labels,pi):
    # Sampling in the evaluator only. The network never sees order, labels or the other pair.
    random=np.random.default_rng(42)
    pairs=[]
    blank=[]
    for i,b in enumerate(s.split(256)):
        v,k=b[:,pi].sort(dim=1,descending=True,stable=True)
        h=(-v.log()).cpu().numpy()
        for m,(order,logs) in enumerate(zip(k.cpu().numpy(),h)):
            ix=i*256+m
            p,z=match_row(order,logs,labels,y[ix],random)
            for r in p:pairs.append((ix,*r))
            if z[0]!=-1:blank.append([ix,*z])
    xa=np.asarray(pairs,dtype=np.float64)
    xb=np.asarray(blank,dtype=np.int64).reshape(-1,3)
    pi=pi.cpu().numpy()
    xa[:,2:6]=pi[xa[:,2:6].astype(int)]
    xb[:,1:]=pi[xb[:,1:]]
    print(j,'cohorts',len(xa),np.bincount(xa[:,1].astype(int)),len(xb),flush=True)
    return xa,xb


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    p,q,top,s,sha,check=freeze(j,v)
    del p,q,top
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
    for k in mean:assert abs(np.subtract(mean[k],prev['metrics'][k+'_base'])).max()<1.e-7
    a,b=matched(j,s['four'],y,L.cpu().numpy(),pi)
    assert len(a)>0 and len(b)>0
    assert (nums['four'][b[:,0],2]>0).all()
    dst=Path('pair_panels'+j+'.npz')
    assert not dst.exists()
    np.savez(dst,examples=a,blank=b)
    ident=hashlib.sha256(dst.read_bytes()).hexdigest()
    print(j,'locked',ident,flush=True)
    kd=replay(j,rows,ranks,L,Y)
    save('panel_pairs',j,dict(metrics=mean,sha=ident,inputs=sha,check=check,kd=kd,
         coverage=dict(n=len(y),queries=int(len(np.unique(a[:,0]))),groups=np.bincount(a[:,1].astype(int)).tolist(),
                       blank=int((nums['four'][:,2]>0).sum()),blank_wide=len(b)),
         bands=EDGES,seconds=time.monotonic()-start,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    model=load()
    for j in '12':run(j,model)
    print('DONE')
