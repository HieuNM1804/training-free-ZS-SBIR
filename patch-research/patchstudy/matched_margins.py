"""Paired diagnostic. Fit nothing. Freeze four scorers independently before sampling any pairs."""
from name_exchange import freeze,load,cv2
from direct_core import init,verified,labels,save,t,np
from matched_grade import means
from ranking_depth import measure
from direct_verify import replay
from pathlib import Path
import math,hashlib,time,json

SEED=42
TRIES=128
TOL=.01
A,B=math.log(1.25),math.log(2.0)


def lock(j,v):
    p,q,top,s,sha,ck=freeze(j,v)
    del p,q,top
    old='panel_pairs_'+j+'.json'
    sha[old]=verified((old,'panel_pairs'))
    prev=json.loads(Path(old).read_bytes())
    assert ck['score_hash']==prev['check']['score_hash']
    x=t.tensor(np.load('matched'+j+'.npy'),device='cuda')
    H=t.tensor(np.load('photo'+j+'.npy').T.copy(),device='cuda')
    z=means(x[:,:,0])
    scores={'p376_log':s['four'].log(),'p376_raw_log':s['raw'].log(),
            'fp':z['raw']@H.T,'fp_four':z['four']@H.T}
    assert all(a.isfinite().all() for a in scores.values())
    ck['locked']={k:hashlib.sha256(a.cpu().numpy()).hexdigest() for k,a in scores.items()}
    return scores,sha,ck,prev


def grouped(ids,n):
    rows=[t.where(ids==i)[0] for i in range(n)]
    return t.nn.utils.rnn.pad_sequence(rows,batch_first=True,padding_value=-1)


def draw(cost,top,rank,Y,L):
    # Smaller cost is better. Each stratum draws a high-ranked mistake
    # then a lower true positive, never using the FP scores for selection.
    n=len(Y)
    nc=int(Y.max())+1
    photos,sketches=grouped(L,nc),grouped(Y,nc)
    gen=t.Generator(device='cuda').manual_seed(SEED)
    def uniform(size):
        return t.rand(size,device='cuda',generator=gen,dtype=t.float64)
    out=[]
    for start in range(0,n,192):
        q=t.arange(start,min(start+192,n),device='cuda')
        i=q[:,None]
        hi=top[q]
        pos=photos[Y[q]]
        good,ordr=cost[i,pos].masked_fill(pos<0,math.inf).sort(dim=1,stable=True)
        lo=pos.gather(1,ordr)
        margin=cost[i,hi]
        bounds=[t.searchsorted(good,margin+edge) for edge in (A,B)]
        bounds.append((pos>=0).sum(1,keepdim=True).expand_as(hi))
        for band in (0,1):
            left,right=bounds[band:band+2]
            eligible=(L[hi]!=Y[i])&(right>left)
            count=eligible.sum(1)
            # Sample with replacement using the prefix count of legal high photos.
            k=(uniform((len(q),TRIES))*count[:,None]).long()
            idx=t.searchsorted(eligible.long().cumsum(1),k,right=True).clamp_max(199)
            lower=left.gather(1,idx)
            width=(right-left).gather(1,idx)
            slot=(lower+(uniform(idx.shape)*width).long()).clamp(0,lo.size(1)-1)
            high=hi.gather(1,idx)
            low=lo.gather(1,slot)
            rivals=sketches[L[high]]
            gap=cost[i,low]-cost[i,high]
            # A control has the same two photos in the same order, same top-200
            # membership of the stronger photo and essentially the same score ratio.
            g2=cost[rivals,low[:,:,None]]-cost[rivals,high[:,:,None]]
            ok=(rivals>=0)&(rank[rivals,high[:,:,None]]<=200)
            ok &= (g2>=(A if not band else B))&(g2<(B if not band else math.inf))
            ok &= (g2-gap[:,:,None]).abs()<=TOL
            kept=ok.any(2)&(count[:,None]>0)
            ix=t.where(kept.any(1))[0]
            first=kept[ix].long().argmax(1)
            suitable=ok[ix,first]
            pick=(uniform((len(ix),))*suitable.sum(1)).long()
            col=(suitable.long().cumsum(1)>pick[:,None]).long().argmax(1)
            other=rivals[ix,first,col]
            out.append(t.stack([q[ix],other,high[ix,first],low[ix,first],t.full_like(other,band)],1))
    return t.cat(out)


def bootstrap(X,a,b,n):
    # Resample classes jointly at both endpoints of a matched pair.
    # Fixed matches, no assumption that several appearances of one sketch are independent.
    assert (a!=b).all()
    frame=np.column_stack([np.ones(len(a)),X])
    key=a*n+b
    keys,idx=np.unique(key,return_inverse=True)
    bins=np.zeros((len(keys),frame.shape[1]))
    np.add.at(bins,idx.ravel(),frame)
    w=np.random.default_rng(SEED).multinomial(n,np.ones(n)/n,10000)
    z=(w[:,keys//n]*w[:,keys%n]).astype(float)@bins
    z=z[z[:,0]>0]
    ci=np.quantile(z[:,1:]/z[:,0,None],[.025,.975],axis=0)
    return np.vstack([X.mean(0),ci]).T.tolist(),len(z)


def report(scores,ranks,m,Y,L):
    a,b,h,l,u=m.T
    assert (L[h]==Y[b]).all() and (L[l]==Y[a]).all() and (Y[a]!=Y[b]).all()
    assert (ranks[a,h]<=200).all() and (ranks[b,h]<=200).all()
    assert len(t.unique(m[:,[0,4]],dim=0))==len(m)
    vals={}
    for k,s in scores.items():
        x=s[a,l].double()-s[a,h].double()
        y=s[b,h].double()-s[b,l].double()
        if k=='p376_log':
            gaps=t.stack([-x,y],1)
            assert (gaps>=A-1.e-10).all() and ((gaps>=B)==u[:,None].bool()).all()
            assert (x+y).abs().max()<=TOL+1.e-12
        rep,ret=[50*(1+d.sign()) for d in (x,y)]
        vals[k]=dict(repair=rep,retain=ret,balanced=(rep+ret)/2,assignment=50*(1+(x+y).sign()),
                     both=rep*ret/100,both_wrong=(100-rep)*(100-ret)/100)
    comp={}
    for key in ('balanced','assignment'):
        for k in ('p376_log','fp','p376_raw_log'):
            comp[key+'_vs_'+k]=vals['fp_four'][key]-vals[k][key]
    vals['delta']=comp
    X=t.stack([v for row in vals.values() for v in row.values()],1).cpu().numpy()
    ya,yb=Y[a].cpu().numpy(),Y[b].cpu().numpy()
    bounds,J=bootstrap(X,ya,yb,int(Y.max())+1)
    it=iter(bounds)
    stats={k:{m:next(it) for m in d} for k,d in vals.items()}
    return dict(n=len(a),queries=len(a.unique()),controls=len(b.unique()),classes=[len(np.unique(y)) for y in (ya,yb)],
        class_pairs=int(len(t.unique(t.stack([Y[a],Y[b]],1),dim=0))),bootstrap_valid=J,
        ratio_median=gaps.median(0).values.exp().tolist(),max_logdiff=float((gaps[:,1]-gaps[:,0]).abs().max()),
        high_rank=[float(ranks[o,h].median()) for o in (a,b)],low_rank=[float(ranks[o,l].median()) for o in (a,b)],
        stats=stats)


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    scores,sha,ck,prev=lock(j,v)
    names,L,Y,pi=labels(j)
    rows,rank_cpu={},{}
    metrics={}
    for k,w in scores.items():
        packs=[measure(a[:,pi],L,b,True) for a,b in zip(w.split(384),Y.split(384))]
        rows[k],rank_cpu[k]=[t.cat(items) for items in zip(*packs)]
        c=int(j)-1
        metrics[k]=rows[k][:,[c,c+2,4,5,11]].mean(0).tolist()
    for k,o in [('p376_log','four'),('p376_raw_log','raw')]:
        assert abs(np.subtract(metrics[k],prev['metrics'][o])).max()<1.e-7
    print(j,'metrics',metrics,flush=True)
    kd=replay(j,rows,rank_cpu,L,Y)
    rank=t.round((1-rank_cpu['p376_log'].double().cuda())*(len(L)+1)).int()
    del rank_cpu
    top=t.empty((len(Y),200),device='cuda',dtype=t.long)
    qi,gi=t.where(rank<=200)
    assert len(qi)==len(Y)*200
    top[qi,rank[qi,gi].long()-1]=gi
    assert (rank.gather(1,top)==t.arange(1,201,device='cuda')).all()
    rank=rank[:,pi.argsort()].contiguous()
    top=pi[top]
    G=L[pi.argsort()]
    blank=(rows['p376_log'][:,4].cuda()>0)
    m=draw(-scores['p376_log'],top,rank,Y,G)
    digest=hashlib.sha256(m.cpu().numpy()).hexdigest()
    print(j,'matches',len(m),digest,flush=True)
    groups={}
    for name,z in [('all',m[:,4]>=0),('moderate',m[:,4]==0),('large',m[:,4]==1),('blank',blank[m[:,0]])]:
        if z.any():
            r=report(scores,rank,m[z],Y,G)
            print(j,name,r['n'],{k:[round(d[i][0],3) for i in ('balanced','assignment')]
                for k,d in r['stats'].items() if k!='delta'},flush=True)
            groups[name]=r
    save('matched_margins',j,dict(diagnostic_only=True,seed=SEED,tries=TRIES,tol=TOL,ratios=[1.25,2],
          n=len(Y),blank=int(blank.sum()),metrics=metrics,kd=kd,groups=groups,sha=digest,inputs=sha,
          check=ck,seconds=time.monotonic()-start,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),workers=len(scores)))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    model=load()
    for j in '12':run(j,model)
    print('DONE')
