"""Evaluate coherent-light evidence against two matched permutations and three natural controls."""
from shared_light_encode import Surface,paths,extract,load,cv2,threadpool_limits
from fill_choice_encode import Images,visual
from direct_core import features,post,labels,init,save,t,np,verified,interval
from direct_verify import replay
from template_retention import report
from ranking_depth import measure
from early_coverage import after
from inversion_change import groups
import time


def verify(j,v,T,Q,Z,P,n=12):
    _,g,_,s,_=paths('sketchy_'+j)
    def calc(iq,ig):
        ds=Surface([s[k] for k in iq])
        raw,a,x,b,info=[t.stack(z).cuda() for z in zip(*(ds[i] for i in range(len(ds))))]
        q=post(visual(v,raw)[1].double(),T)
        z=extract(v,raw,a,x,b,False)[0]
        views=post(z.flatten(0,1).double(),T).view(len(iq),4,-1).mean(1)
        combined=t.where(info[:,0:1]==0,q,(q+views)*.5)
        photos=Images([g[k] for k in ig])
        rgb=t.stack([photos[i] for i in range(len(ig))]).cuda()
        return combined@post(visual(v,rgb)[2].double(),T).T
    iq=np.linspace(0,len(Q)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    q=post(Q[iq].double(),T)
    u=post(Z[iq,:4].reshape(-1,512).double(),T).view(n,4,-1).mean(1)
    ref=((q+u)*.5)@P.T
    best=ref.argmax(1).tolist()
    a=t.stack([calc([i],[k])[0,0] for i,k in zip(iq,ig)])
    b=calc(iq,ig)
    c=calc(iq[::-1]+iq[:4],best+ig[::-1]+ig)
    d=calc(iq,best+ig)
    e=calc(iq[::-1]+iq,ig)
    err=[a-b.diag(),b-ref[:,ig],b-c[:n,n:2*n].flip([0,1]),b-c[:n,2*n:].flip(0),b[:4]-c[n:,2*n:],
         b-d[:,n:],d-ref[:,best+ig],b-e[n:],b-e[:n].flip(0)]
    mx=[float(x.abs().max()) for x in err]
    assert max(mx)<2e-4
    return dict(errors=mx,strict_higher=int((ref.max(1).values>ref[:,ig].diag()).sum()),pairs=n,tol=2e-4)


def diagnostic(rows,y,info,oracle,arrivals,col):
    ap={k:z[:,col].numpy() for k,z in rows.items()}
    times={k:t.cat(z).numpy() for k,z in arrivals.items()}
    for k,z in times.items():assert np.max(abs(z[:,0]-ap[k]))<1.e-8
    J={k:a[:,3]+1 for k,a in times.items()}
    jstat={k:dict(position=interval(x,y),delta=interval(J['test']-x,y),
        r1=interval(100.*(x==1),y),classes=float((times[k][:,4:]<=200).sum(1).mean())) for k,x in J.items()}
    ceilings={k:t.cat(a).numpy() for k,a in oracle.items()}
    best={k:s.max(1) for k,s in ceilings.items()}
    oracle={k:dict(mean=interval(a,y),over_average=interval(a-ap[k],y),
                fixed=ceilings[k].mean(0).tolist()) for k,a in best.items()}
    oracle['diff']=interval(best['test']-best['regions'],y)
    count,n,changed,_,mx=info.T
    a=changed/count.clip(1)
    def describe(z):
        return dict(n=int(z.sum()),cover=float(a[z].mean()),area=float(count[z].mean()),
                    delta={k:interval((ap['test']-ap[k])[z],y[z]) for k in ['two','regions','pixel','flip']},
                    region_max=float(np.abs((ap['test']-ap['regions'])[z]).max()))
    strata={k:describe(z) for k,z in dict(no=count==0,single=n==1,several=n>1,changed=changed>0,
                        all=np.ones(len(n),bool)).items() if z.any()}
    return dict(ordinal=jstat,ceilings=oracle,sub=strata,coverage=float(changed.sum()/count.sum()))


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    F,H,Q,B,T,V,sha=features(j)
    T=T.double()
    P=post(B.double(),T)
    file='light'+j+'.npz'
    sha[file]=verified((file,'shared_light_encode'))
    with np.load(file) as src:
        Z=t.tensor(src['q'],device=T.device)
        info=src['info']
    file='mirror'+j+'.npy'
    sha[file]=verified((file,'mirror_encode'))
    M=t.tensor(np.load(file)[:,1],device=T.device)
    blank=info[:,0]==0
    Z[blank,:13]=Q[blank,None]
    Z[blank,13]=M[blank]
    ck=verify(j,v,T,Q,Z,P)
    print(j,'checks',ck)
    names,L,Y,pi=labels(j)
    col=int(j)-1
    rows,ranks,arrivals={},{},{}
    ceilings={'test':[],'regions':[]}
    for i in range(0,len(Q),128):
        sl=slice(i,i+128)
        q=post(Q[sl].double(),T)
        a=q@P.T
        flat=post(Z[sl,12].double(),T)
        flip=post(Z[sl,13].double(),T)
        d=dict(fp=F[sl]@H.T,p376=a,two=((q+flat)*.5)@P.T,
               flip=((q+flat+post(M[sl].double(),T)+flip)*.25)@P.T)
        for index,k in enumerate(['test','regions','pixel']):
            blobs=Z[sl,index*4:index*4+4].reshape(-1,512)
            law=post(blobs.double(),T).reshape(len(q),4,-1)
            d[k]=((q+law.mean(1))*.5)@P.T
            if k=='test':d['no_base']=law.mean(1)@P.T
            if k in ceilings:
                raw=((q[:,None]+law)*.5).reshape(len(blobs),-1)@P.T
                raw=raw.reshape(len(q),4,-1)
                assert (raw.mean(1)-d[k]).abs().max()<1.e-11
                ceilings[k].append(t.stack([measure(z[:,pi],L,Y[sl],False)[0][:,col] for z in raw.unbind(1)],1))
        for k,s in d.items():
            ranked=s[:,pi]
            u,r=measure(ranked,L,Y[sl],True)
            if k not in ranks:ranks[k]=t.empty(len(Y),len(P),dtype=t.float32)
            rows.setdefault(k,[]).append(u)
            ranks[k][sl]=r
            arrivals.setdefault(k,[]).append(after(ranked,L,Y[sl],len(names),col))
        if i%3072==0:print(j,'score',i,round(time.monotonic()-start,1))
    out=report(j,names,rows,L,Y,ck,sha)
    print(j,'frozen',{k:round(r[0],3) for k,r in out['metrics'].items()})
    rows={k:t.cat(r) for k,r in rows.items()}
    out.update(diagnostic(rows,Y.cpu().numpy(),info,ceilings,arrivals,col))
    print(j,'ceilings',out['ceilings']['diff'],'vs component',out['delta']['regions'][0])
    out['inversions']=groups(j,names,rows,ranks,Y,L,P,Q,H,B,pi,T,['p376','two','test','regions','flip'])
    out['kd']=replay(j,rows,ranks,L,Y)
    out.update(seconds=time.monotonic()-start,workers=8,peak=t.cuda.max_memory_allocated())
    save('shared_light_grade',j,out)


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    v=load()
    with threadpool_limits(limits=1):
        from pathlib import Path
        for j in '12':
            start=time.monotonic()
            while True:
                log=Path('shared_light_encode.log').read_text()
                if 'shared_light_encode_'+j+'.json' in log:break
                if 'Traceback' in log or 'DONE' in log or time.monotonic()-start>600:
                    raise RuntimeError(log[-256:])
                time.sleep(3)
            run(j,v)
    print('DONE')
