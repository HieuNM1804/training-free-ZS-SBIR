"""A labeled diagnostic of exact-name mediation. No label enters the four retrieval score functions."""
from direct_core import features,post,labels,init,save,t,np,verified,interval
from direct_verify import replay
from ranking_depth import measure
from template_retention import report
from error_triad import tags
from fill_choice_encode import visual
from open_encode import Interior,load,paths,cv2
from gallery import Images
from pathlib import Path
import time,json


def laws(Q,M,Z,W,T):
    a,b,c,d=[post(x.double(),T) for x in (Q,M,Z,W)]
    return dict(p376=a,two=(a+c)*.5,mirror=(a+b)*.5,test=(a+b+c+d)*.25)


def verify(j,v,T,P,F,H,features,n=12):
    _,g,_,s,_=paths('sketchy_'+j)
    def calc(iq,ig):
        ds=Interior([s[k] for k in iq])
        raw,a,_=[t.stack(z).cuda() for z in zip(*(ds[i] for i in range(len(ds))))]
        gray=1-.5*a*(raw.amin(-1)==255)
        filled=raw*gray[:,:,:,None]
        variants=t.cat([raw,raw.flip(2),filled,filled.flip(2)],0)
        f,u,_,_=visual(v,variants)
        h,_,b,_=visual(v,t.stack([Images(g)[i] for i in ig]).cuda())
        p=post(b.double(),T)
        return t.stack([f[:len(iq)].double()@h.double().T,
                    *[r@p.T for r in laws(*u.chunk(4),T).values()]],1)
    iq=np.linspace(0,len(s)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    ref=t.stack([F[iq].double()@H.double().T,*[u@P.T for u in laws(*[x[iq] for x in features],T).values()]],1)
    best=ref.argmax(2).flatten().tolist()
    count=len(best)
    a=t.stack([calc([i],[k])[0,:,0] for i,k in zip(iq,ig)])
    b=calc(iq,ig)
    c=calc(iq[::-1]+iq[:4],best+ig[::-1]+ig)
    d=calc(iq,best+ig)
    e=calc(iq[::-1]+iq,ig)
    errors=[a-b.diagonal(dim1=0,dim2=2).T,b-ref[:,:,ig],b-c[:n,:,count:count+n].flip([0,2]),
            b-c[:n,:,count+n:].flip(0),b[:4]-c[n:,:,count+n:],b-d[:,:,count:],d-ref[:,:,best+ig],
            b-e[n:],b-e[:n].flip(0)]
    mx=t.stack([q.abs().amax(0) if q.ndim==2 else q.abs().amax((0,2)) for q in errors]).amax(0)
    assert float(mx.max())<2.e-4
    return dict(max_abs=mx.tolist(),strict_higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist(),
         pairs=n,tol=2e-4)


def attribution(rows,names,Y,ids,col):
    y=Y.cpu().numpy()
    x={k:s[:,col].numpy() for k,s in rows.items()}
    known=(ids[Y]>=0).cpu().numpy()
    d={}
    for tag,suffix in [('all',''),('removed','_rm')]:
        a,b,c,z=[x[k+suffix] for k in ['p376','two','mirror','test']]
        d[tag]=dict(base=a,final=z,gain=z-a,fill=(b-a+z-c)*.5,flip=(c-a+z-b)*.5,
                    interaction=z+a-b-c)
        assert np.max(abs(d[tag]['fill']+d[tag]['flip']-d[tag]['gain']))<1.e-9
    d['by_name']={k:v-d['removed'][k] for k,v in d['all'].items()}
    assert np.max(abs(d['by_name']['gain'][~known]))<1.e-8
    def subset(choose):
        return dict(n=int(choose.sum()),stat={k:{h:interval(v[choose],y[choose]) for h,v in table.items()}
                         for k,table in d.items()})
    perclass={n:dict(n=int((y==i).sum()),mapped=bool(ids[i]>=0),**{
           k:{h:float(v[y==i].mean()) for h,v in table.items()} for k,table in d.items()}) for i,n in enumerate(names)}
    return dict(all=subset(y>=0),mapped=subset(known),unknown=subset(~known),category=perclass)


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    F,H,Q,B,T,V,sha=features(j)
    T=T.double()
    P=post(B.double(),T)
    for file,tag in [('mirror'+j+'.npy','mirror_encode'),('light'+j+'.npz','shared_light_encode'),
                     ('shared_light_grade_'+j+'.json','shared_light_grade')]:
        sha[file]=verified((file,tag))
    old=json.loads(Path(file).read_bytes())
    M=t.tensor(np.load('mirror'+j+'.npy')[:,1],device=T.device)
    with np.load('light'+j+'.npz') as z:
        blank=z['info'][:,0]==0
        Z,W=t.tensor(z['q'][:,12:],device=T.device).unbind(1)
    Z[blank]=Q[blank]
    W[blank]=M[blank]
    feats=[Q,M,Z,W]
    ck=verify(j,v,T,P,F,H,feats)
    print(j,'pixels',ck)
    names,L,Y,pi=labels(j)
    rows,ranks={},{}
    def append(k,s,sl):
        a,r=measure(s[:,pi],L,Y[sl],True)
        rows.setdefault(k,[]).append(a)
        if k not in ranks:ranks[k]=t.empty(len(Q),len(B),dtype=t.float32)
        ranks[k][sl]=r
    for i in range(0,len(Q),384):
        sl=slice(i,i+384)
        for k,a in laws(*[x[sl] for x in feats],T).items():
            append(k,a@P.T,sl)
        append('fp',F[sl]@H.T,sl)
    print(j,'freeze',round(time.monotonic()-start,2))
    out=report(j,names,rows,L,Y,ck,sha)
    for k,r in [('p376','p376'),('two','two'),('test','flip'),('fp','fp')]:
        assert np.allclose(out['metrics'][k],old['metrics'][r],atol=.001,rtol=0)
    ids,sha['mapping']=tags(names,T.device)
    worst=0.
    for i in range(0,len(Q),384):
        sl=slice(i,i+384)
        valid=ids[Y[sl]]>=0
        use=ids[Y[sl]].clamp_min(0)
        p=P.T[use]
        for k,u in laws(*[x[sl] for x in feats],T).items():
            m=u.gather(1,use[:,None])*valid[:,None]
            direct=u.scatter_add(1,use[:,None],-m)
            minus=direct@P.T
            err=float(((u@P.T)-p*m-minus).abs().max())
            worst=max(worst,err)
            assert err<1.e-12
            append(k+'_rm',minus,sl)
    out=report(j,names,rows,L,Y,ck,sha)
    rows={k:t.cat(x) for k,x in rows.items()}
    out['audit']=attribution(rows,names,Y,ids,int(j)-1)
    print(j,'scores',{k:round(u[0],3) for k,u in out['metrics'].items()})
    print(j,'effect',out['audit']['all']['stat']['by_name']['gain'])
    out['kd']=replay(j,rows,ranks,L,Y)
    out.update(seconds=time.monotonic()-start,workers=9,max_err=worst,peak=t.cuda.max_memory_allocated())
    save('name_removal',j,out)


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    v=load()
    for j in '12':run(j,v)
    print('DONE')
