"""Is the escape path informative after matching exact distance to ink?"""
from direct_core import features,post,labels,init,save,t,np,verified,interval
from ranking_depth import measure,metrics
from template_retention import report
from fill_choice_encode import visual
from closure_encode import Interior,Images,load,paths,cv2,Path
from open_encode import KEYS
import time,multiprocessing as mp

CHECK=('test','p376','closed','inside','perm','mean','disk','thick')


def pixels(j,v,T,Q,Z,P):
    _,g,_,q,_=paths('sketchy_'+j)
    def score(i,k):
        ds=Interior([q[u] for u in i])
        raw,a,d2=[t.stack(c).cuda() for c in zip(*(ds[u] for u in range(len(i))))]
        g0=.5*a*(raw.amin(-1)==255)
        x=visual(v,raw)[1]
        y=visual(v,raw.float()*(1-g0[...,None]))[1]
        gp=Images([g[u] for u in k])
        b=visual(v,t.stack([gp[u] for u in range(len(k))]).cuda())[2]
        return ((post(x.double(),T)+post(y.double(),T))/2)@post(b.double(),T).T
    n=12
    iq=np.linspace(0,len(q)-1,n,dtype=int).tolist()
    ie=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    ref=((post(Q[iq].double(),T)+post(Z[iq].double(),T))/2)@P.T
    high=ref.argmax(1).tolist()
    a=t.stack([score([i],[k])[0,0] for i,k in zip(iq,ie)])
    b=score(iq,ie)
    c=score(iq[::-1]+iq[:3],high+ie[::-1]+ie)
    d=score(iq,high+ie)
    e=score(iq[::-1]+iq,ie)
    err=[a-b.diag(),b-ref[:,ie],b-c[:n,n:2*n].flip([0,1]),b-c[:n,2*n:].flip(0),b[:3]-c[n:,2*n:],
         b-d[:,n:],d-ref[:,high+ie],b-e[n:],b-e[:n].flip(0)]
    mx=[float(u.abs().max()) for u in err]
    assert max(mx)<2e-4
    return dict(errors=mx,strict_higher=int((ref.max(1).values>ref[:,ie].diag()).sum()),pairs=n,tol=2e-4)


def official(k):
    it=metrics.metric_batches(zip(ranks[k],ys),ls,0 if split=='1' else 200,100 if split=='1' else 200,1)
    kd=100*t.cat(list(it)).double()
    err=float((kd-rows[k][:,[int(split)-1,int(split)+1]]).abs().max())
    assert err<.001
    return dict(n=len(ys),mean=kd.mean(0).tolist(),err=err)


def sub(table,y,m,j,auc):
    g,c=m.T
    assert (c<=g).all()
    out={}
    for key,a in [('majority',g>2*c),('other',(g<=2*c)&(g>0)),('zero',g==0),
                  ('only_open',(g>0)&(c==0)),('only_closed',(g>0)&(c==g)),('all',np.ones(len(g),bool))]:
        if not a.any():continue
        x={k:v[a,int(j)-1].numpy() for k,v in table.items()}
        def delta(vec):
            return {k:interval(vec['test']-v,y[a]) for k,v in vec.items() if k!='test'}
        out[key]=dict(n=int(a.sum()),classes=len(np.unique(y[a])),metrics={k:float(v.mean()) for k,v in x.items()},
                      delta=delta(x),auc_delta=delta({k:v[a] for k,v in auc.items()}))
    return out


@t.inference_mode()
def run(j,v):
    global ranks,ys,ls,rows,split
    for _ in range(600):
        log=Path('open_encode.log').read_text()
        if 'open_encode_'+j+'.json ' in log:break
        if 'Traceback' in log:raise RuntimeError(log[-430:])
        time.sleep(2)
    else:raise TimeoutError(j)
    start=time.monotonic()
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    P=post(B.double(),T)
    file='open'+j+'.npz'
    hashes[file]=verified((file,'open_encode'))
    with np.load(file) as d:
        assert tuple(d['keys'])==KEYS
        z=t.tensor(d['q'],device=T.device)
        mass=d['mass']
    file='mirror'+j+'.npy'
    hashes[file]=verified((file,'mirror_encode'))
    z=t.cat([z,t.tensor(np.load(file)[:,1:2],device=T.device)],1)
    z[mass[:,0]==0,:7]=Q[mass[:,0]==0,None]
    z[mass[:,1]==0,1]=Q[mass[:,1]==0]
    same=(mass[:,0]==mass[:,1])
    z[same,1:7]=z[same,0:1].clone()
    # Disk centers are impossible when g == c and b>0.
    z[same,7]=z[same,0].clone()
    check=pixels(j,v,T,Q,z[:,0],P)
    print('pixel',j,check)
    names,L,Y,pi=labels(j)
    ys,ls,split=Y.cpu(),L.cpu(),j
    ranks={k:t.empty(len(Q),len(B),dtype=t.float32) for k in CHECK}
    rows={}
    auc={}
    tags=(*KEYS,'mirror')
    for i in range(0,len(Q),160):
        sl=slice(i,i+160)
        p0=post(Q[sl].double(),T)@P.T
        w=post(z[sl].flatten(0,1).double(),T)@P.T
        w=w.reshape(-1,len(tags),len(B))
        scores=dict(fp=F[sl]@H.T,p376=p0,single=w[:,0])
        scores.update(zip(tags,((p0[:,None]+w)/2).unbind(1)))
        valid=Y[sl,None]==L[None]
        r=valid.sum(1)
        for k,s in scores.items():
            a,u=measure(s[:,pi],L,Y[sl],True)
            rows.setdefault(k,[]).append(a)
            if k in ranks:ranks[k][sl]=u
            # Sum of ranks of positives minus 1+...+r counts all ordered inversions.
            rank=((1-u.cuda().double())*(len(L)+1)).round()
            bad=(valid*rank).sum(1)-r*(r+1)/2
            zauc=100*(1-bad/(r*(len(L)-r)))
            assert zauc.min()>=0 and zauc.max()<=100
            auc.setdefault(k,[]).append(zauc.cpu())
    out=report(j,names,rows,L,Y,check,hashes)
    rows={k:t.cat(w) for k,w in rows.items()}
    print('scored',j,{k:round(a[0],3) for k,a in out['metrics'].items()})
    with mp.get_context('fork').Pool(processes=len(ranks)) as pool:
        out['kd']=dict(zip(ranks,pool.map(official,list(ranks))))
    ranks.clear()
    auc={k:t.cat(w).numpy() for k,w in auc.items()}
    import json
    ref='closure_eval_'+j+'.json'
    hashes[ref]=verified((ref,'closure_eval'))
    old=json.loads(Path(ref).read_bytes())
    out['repeat_map']={k:out['metrics'][k][0]-old['metrics'][k][0] for k in ('test','closed','mirror','p376','fp')}
    assert max(map(abs,out['repeat_map'].values()))<.005
    out['sub']=sub(rows,ys.numpy(),mass,j,auc)
    out.update(workers=len(CHECK),seconds=time.monotonic()-start)
    save('open_eval',j,out)


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    v=load()
    for j in '12':run(j,v)
    print('DONE')
