"""Compare the two endpoints, selected without labels, with KD-SBIR on each query."""
from direct_core import features,post,labels,init,save,t,np,verified,interval,independent
from ranking_depth import measure,metrics
from template_retention import report
from template_retention_bank import words
from stroke_pair import decide,score,VOTES,K
from pathlib import Path
import time,multiprocessing as mp,json,hashlib

CHECK=('left','right','test','p376','two','fp')


def official(k):
    it=metrics.metric_batches(zip(ranks[k],ys),ls,0 if split=='1' else 200,100 if split=='1' else 200,1)
    kd=100*t.cat(list(it)).double()
    err=float((kd-rows[k][:,[int(split)-1,int(split)+1]]).abs().max())
    assert err<.001
    return dict(n=len(ys),mean=kd.mean(0).tolist(),err=err)


def diagnostics(j,y,names,tables,c):
    tag=Path(__file__).with_name('label_ids_eval.json')
    labels=json.loads(tag.read_bytes())
    mapping={int(k):i for i,k in enumerate(words())}
    lookup=np.array([mapping.get(labels[x],-1) for x in names])
    exact=(c['idx']==lookup[y,None]).any(1)
    ok=c['ok']
    v=c['vote']
    a=tables['left'][:,int(j)-1].numpy()
    b=tables['right'][:,int(j)-1].numpy()
    assert np.all(a[~ok]==b[~ok])
    gain=(a-b)[:,None]*v/2
    assert np.max(np.abs(np.where(v[:,0]>=0,a,b)-tables['test'][:,int(j)-1].numpy()))<1e-8
    def group(mask):
        cl=y[mask]
        g=gain[mask]
        d=(a-b)[mask]
        def ci(x):return interval(x,cl)
        ids,inv=np.unique(cl,return_inverse=True)
        rng=np.random.default_rng(42)
        weight=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),10000)
        mass=np.bincount(inv,weights=abs(d))
        denom=weight@mass
        def vote(i):
            if not mass.sum():return [None]*3
            w=np.bincount(inv,weights=2*g[:,i])
            u=denom>0
            acc=(weight[u]@w)/denom[u]
            return (50+50*np.r_[w.sum()/mass.sum(),np.quantile(acc,[.025,.975])]).tolist()
        return dict(n=len(d),classes=len(ids),different=int((d!=0).sum()),positive=int((d>0).sum()),
                    oracle_gain=ci(abs(d)/2),mean_increase=float(c['add'][mask].mean()),
                    accuracy={k:vote(i) for i,k in enumerate(VOTES)},
                    gain={k:ci(g[:,i]) for i,k in enumerate(VOTES)},
                    contrast={k:ci(g[:,0]-g[:,i]) for i,k in enumerate(VOTES) if i})
    sets=dict(all=np.ones(len(ok),bool),valid=ok,strict=c['strict'],no_label=ok&~exact,has_label=ok&exact)
    res={k:group(m) for k,m in sets.items() if m.any()}
    res['label_file']=hashlib.sha256(tag.read_bytes()).hexdigest()
    res['ratios']=np.quantile(c['ratios'][ok],[.5,.95,1],axis=0).tolist()
    res['map_by_class']={name:dict(n=int((y==i).sum()),valid=int((ok&(y==i)).sum()),
                       contribution=float(gain[y==i,0].mean())) for i,name in enumerate(names)}
    return res


@t.inference_mode()
def run(j):
    global ranks,ys,ls,rows,split
    for _ in range(600):
        log=Path('stroke_erase.log').read_text()
        if 'stroke_erase_'+j+'.json ' in log:break
        if 'Traceback' in log:raise RuntimeError(log[-430:])
        time.sleep(2)
    else:raise TimeoutError(j)
    start=time.monotonic()
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    P=post(B.double(),T)
    file='open'+j+'.npz'
    hashes[file]=verified((file,'open_encode'))
    with np.load(file) as src:
        Z=t.tensor(src['q'][:,0],device=T.device)
        Z[src['mass'][:,0]==0]=Q[src['mass'][:,0]==0]
    file='erase'+j+'.npz'
    hashes[file]=verified((file,'stroke_erase'))
    with np.load(file) as src:
        base,removed,active=[t.tensor(src[k],device=T.device) for k in ('q','removed','active')]
    gen=t.Generator(device=T.device).manual_seed(42)
    rot=t.linalg.qr(t.randn((512,512),device=T.device,dtype=T.dtype,generator=gen)).Q
    def read(idx):
        q=post(Q[idx].double(),T)
        z=post(Z[idx].double(),T)
        return decide(q,z,F[idx],base[idx],removed[idx],active[idx],T,rot),q,z
    def one(x,b):
        d=read(x)[0]
        return score(d,post(b.double(),T))[2]
    ck=independent(one,t.arange(len(Q),device=T.device),B)
    assert max(ck['max_abs'])<1e-9
    names,L,Y,pi=labels(j)
    ys,ls,split=Y.cpu(),L.cpu(),j
    ranks={k:t.empty(len(Q),len(B),dtype=t.float32) for k in CHECK}
    rows={}
    c={}
    for i in range(0,len(Q),320):
        sl=slice(i,i+320)
        d,q,z=read(sl)
        for k,v in d.items():
            if k!='root':c.setdefault(k,[]).append(v.cpu())
        a,b,u=score(d,P)
        for k,v in dict(fp=F[sl]@H.T,p376=q@P.T,two=((q+z)*.5)@P.T,left=a,right=b,test=u).items():
            w,r=measure(v[:,pi],L,Y[sl],True)
            rows.setdefault(k,[]).append(w)
            ranks[k][sl]=r
    out=report(j,names,rows,L,Y,ck,hashes)
    rows={k:t.cat(v) for k,v in rows.items()}
    c={k:t.cat(v).numpy() for k,v in c.items()}
    out['decision']=diagnostics(j,ys.numpy(),names,rows,c)
    print(j,out['decision']['all']['gain'],out['decision']['valid']['n'])
    with mp.get_context('fork').Pool(processes=len(ranks)) as pool:
        out['kd']=dict(zip(ranks,pool.map(official,list(ranks))))
    ranks.clear()
    out.update(k=K,workers=len(CHECK),seconds=time.monotonic()-start)
    save('stroke_grade',j,out)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
