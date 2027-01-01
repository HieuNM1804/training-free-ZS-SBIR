"""Post-ranking, source-disjoint check of the low-AP fill gains."""
from direct_core import features,post,labels,independent,init,save,t,np,verified,interval
from ranking_depth import measure,original
from template_retention import report
from gallery import paths
from pathlib import Path
import time


def partitions(y,source):
    rng=np.random.default_rng(42)
    u=np.unique(y)
    side=np.full(len(y),-1)
    for c in u:
        ids=rng.permutation(np.unique(source[y==c]))
        assert len(ids)==100
        for k in (0,1):
            side[np.isin(source,ids[k::2])]=k
    assert set(side)=={0,1}
    return side


def mean_group(x,g):
    return np.bincount(g,weights=x)/np.bincount(g).clip(min=1)


def sources(j,names,y,out):
    files=paths('sketchy_'+j)[3]
    # Only post-ranking diagnostics use filenames or labels.
    ids=np.array([p.parent.name+'/'+p.stem.rsplit('-',1)[0] for p in files])
    u,g=np.unique(ids,return_inverse=True)
    side=partitions(y,g)
    n=np.bincount(g)[g]
    a={k:v[:,int(j)-1] for k,v in out.items()}
    def subset(ix):
        m=y[ix]
        def effect(d):return interval(d[ix],m)
        z=dict(n=int(ix.sum()),classes=len(np.unique(m)),metrics={k:float(v[ix].mean()) for k,v in a.items()},
               delta={k:effect(a['test']-v) for k,v in a.items() if k!='test'})
        return z
    hard={}
    for ref in ('p376','fp'):
        sel=np.zeros(len(y),bool)
        classes=[]
        for k in (0,1):
            train=side!=k
            key=mean_group(a[ref][train],y[train])
            chosen=key.argsort(kind='stable')[:len(names)//4]
            classes.append([names[c] for c in chosen])
            sel|=np.isin(y,chosen)&(side==k)
        hard[ref]=dict(classes=classes,low=subset(sel),others=subset(~sel))
    d=a['test']-a['p376']
    oracle={}
    # Oracle based on realized AP. Other-drawing mean decision is not an upper bound.
    diff=(np.bincount(g,weights=d)[g]-d)/(n-1).clip(min=1)
    for key,choice in dict(query=d>0,category=mean_group(d,y)[y]>0,other_drawings=(diff>0)&(n>1),
                       other_sources=mean_group(d,y*2+side)[2*y+1-side]>0).items():
        x=d*choice
        oracle[key]=dict(rate=float(choice.mean()),score=float((a['p376']+x).mean()),
                        gain=interval(x,y))
    a0=(a['p376']<a['test'])
    d0=a['test']-a['inside']
    return dict(n_sources=len(u),side0=int((side==0).sum()),single=int((n==1).sum()),hard=hard,
                oracle=oracle,average=interval(d,y),win_fraction=float(a0.mean()),
                n_classes_better=int((mean_group(d0,y)>0).sum()),
                replace_worse=interval(d.clip(max=0),y),replace_better=interval(d.clip(min=0),y))


@t.inference_mode()
def run(j):
    for _ in range(600):
        log=Path('fill_location_encode.log').read_text()
        if 'fill_location_encode_'+j+'.json ' in log:break
        if 'Traceback' in log:raise RuntimeError(log[-430:])
        time.sleep(2)
    else:raise TimeoutError(j)
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    P=post(B.double(),T)
    x='fill_location'+j+'.npz'
    hashes[x]=verified((x,'fill_location_encode'))
    z=t.tensor(np.load(x)['q'],device=T.device)
    check=independent(lambda q,b:post(q.double(),T)@post(b.double(),T).T,z[:,0],B)
    assert max(check['max_abs'])<1e-10
    names,L,Y,pi=labels(j)
    rows={}
    rank=[]
    for i in range(0,len(Q),384):
        sl=slice(i,i+384)
        all_scores=post(z[sl].flatten(0,1).double(),T)@P.T
        scorers=dict(fp=F[sl]@H.T,p376=post(Q[sl].double(),T)@P.T)
        scorers.update(zip(('test','inside','random','flat','whole'),all_scores.view(-1,5,len(B)).unbind(1)))
        for k,s in scorers.items():
            a,r=measure(s[:,pi],L,Y[sl],k=='test')
            rows.setdefault(k,[]).append(a)
            if r is not None:rank.append(r)
    y=Y.cpu().numpy()
    out={k:t.cat(v).numpy() for k,v in rows.items()}
    d=report(j,names,rows,L,Y,check,hashes)
    d['source']=sources(j,names,y,out)
    print(j,{k:round(v[0],3) for k,v in d['metrics'].items()})
    print(j,d['source']['oracle'])
    for k,v in d['source']['hard'].items():print(j,k,v['classes'],v['low']['delta']['inside'])
    d['kd']=original(rows['test'],rank,L,Y)
    print('official',j,d['kd'])
    save('fill_location',j,d)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
