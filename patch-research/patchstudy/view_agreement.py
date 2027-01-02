"""Conditional agreement of lexical causes on one drawing under reflection versus filling."""
from direct_core import features,post,labels,init,save,t,np,verified,interval
from direct_verify import replay
from ranking_depth import measure
from template_retention import report
from inversion_change import groups
from fill_choice_encode import visual
from open_encode import Interior,load,paths,cv2
from early_coverage import after
from gallery import Images
from pathlib import Path
import time,json


def linked(a,b,c,d,P):
    return (((a*b).sqrt()@P.T)*((c*d).sqrt()@P.T)).sqrt()


def score(a,b,c,d,P):
    x,y,z,w=[q@P.T for q in (a,b,c,d)]
    pooled=((a+b+c+d)*.25)@P.T
    shared=((a*b*c*d).sqrt().sqrt())@P.T
    geom=(x*y*z*w).sqrt().sqrt()
    test=linked(a,b,c,d,P)
    rev=linked(a,c,b,d,P)
    cross=linked(a,d,b,c,P)
    assert (shared>0).all()
    assert (geom<=pooled*(1+1.e-10)).all()
    for s in (test,rev,cross):
        assert (shared<=s*(1+1.e-10)).all() and (s<=geom*(1+1.e-10)).all()
    return dict(test=test,reverse=rev,cross=cross,shared=shared,photo=geom,
                pooled=pooled,two=((a+c)*.5)@P.T,p376=x)


def verify(j,v,T,P,feats,n=12):
    _,g,_,s,_=paths('sketchy_'+j)
    def calc(iq,ig):
        ds=Interior([s[k] for k in iq])
        raw,a,_=[t.stack(z).cuda() for z in zip(*(ds[i] for i in range(len(ds))))]
        gray=1-.5*a*(raw.amin(-1)==255)
        filled=raw*gray[:,:,:,None]
        variants=t.cat([raw,raw.flip(2),filled,filled.flip(2)],0)
        u=visual(v,variants)[1]
        b=visual(v,t.stack([Images(g)[i] for i in ig]).cuda())[2]
        p=post(b.double(),T)
        return linked(*post(u.double(),T).chunk(4),p)
    iq=np.linspace(0,len(s)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    a,b,c,d=[post(x[iq].double(),T) for x in feats]
    ref=linked(a,b,c,d,P)
    best=ref.argmax(1).tolist()
    def conditional(x,y):
        u=x[:,None]*P[ig]
        z=y[:,None]*P[ig]
        return ((u/u.sum(-1,keepdim=True)*z/z.sum(-1,keepdim=True)).sqrt()).sum(-1)
    ratio=(conditional(a,b)*conditional(c,d)).sqrt()
    geom=score(a,b,c,d,P[ig])['photo']
    check=float((ref[:,ig]/geom-ratio).abs().max())
    assert check<1.e-9
    a=t.stack([calc([i],[k])[0,0] for i,k in zip(iq,ig)])
    b=calc(iq,ig)
    c=calc(iq[::-1]+iq[:4],best+ig[::-1]+ig)
    d=calc(iq,best+ig)
    e=calc(iq[::-1]+iq,ig)
    err=[a-b.diag(),b-ref[:,ig],b-c[:n,n:2*n].flip([0,1]),b-c[:n,2*n:].flip(0),b[:4]-c[n:,2*n:],
         b-d[:,n:],d-ref[:,best+ig],b-e[n:],b-e[:n].flip(0)]
    mx=[float(x.abs().max()) for x in err]
    assert max(mx)<2e-4
    return dict(errors=mx,strict_higher=int((ref.max(1).values>ref[:,ig].diag()).sum()),pairs=n,tol=2e-4,bhatt=check)


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    F,H,Q,B,T,V,sha=features(j)
    T=T.double()
    P=post(B.double(),T)
    files=['mirror'+j+'.npy','light'+j+'.npz','name_removal_'+j+'.json']
    for file,tag in zip(files,['mirror_encode','shared_light_encode','name_removal']):
        sha[file]=verified((file,tag))
    old=json.loads(Path(files[2]).read_bytes())
    M=t.tensor(np.load(files[0])[:,1],device=T.device)
    with np.load(files[1]) as z:
        blank=z['info'][:,0]==0
        Z,W=t.tensor(z['q'][:,12:],device=T.device).unbind(1)
    Z[blank],W[blank]=Q[blank],M[blank]
    feats=Q,M,Z,W
    ck=verify(j,v,T,P,feats)
    print(j,'pixels',ck)
    names,L,Y,pi=labels(j)
    rows,ranks,J,loss={},{},{},{}
    col=int(j)-1
    for i in range(0,len(Q),384):
        sl=slice(i,i+384)
        d=score(*[post(x[sl].double(),T) for x in feats],P)
        d['fp']=F[sl]@H.T
        for k,s in d.items():
            a,r=measure(s[:,pi],L,Y[sl],True)
            if k not in ranks:ranks[k]=t.empty(len(Q),len(P),dtype=t.float32)
            rows.setdefault(k,[]).append(a)
            ranks[k][sl]=r
            x=after(s[:,pi],L,Y[sl],len(names),col)
            assert float((x[:,0]-a[:,col]).abs().max())<1.e-7
            J.setdefault(k,[]).append(x[:,3]+1)
        pos=Y[sl,None]==L[None]
        for k in ['test','reverse','cross','shared']:
            fraction=1-(d[k]/d['photo'])[:,pi]
            loss.setdefault(k,[]).append(t.stack([(fraction*z).sum(1)/z.sum(1) for z in (pos,~pos)],1).cpu())
        if i%3840==0:print(j,i,round(time.monotonic()-start,1))
    out=report(j,names,rows,L,Y,ck,sha)
    print(j,'frozen',{k:round(r[0],3) for k,r in out['metrics'].items()})
    for k,other in [('fp','fp'),('p376','p376'),('two','two'),('pooled','test')]:
        assert np.max(abs(np.array(out['metrics'][k])-old['metrics'][other]))<1.e-7
    rows={k:t.cat(r) for k,r in rows.items()}
    y=Y.cpu().numpy()
    J={k:t.cat(z).numpy() for k,z in J.items()}
    out['discovery']={k:dict(mean=interval(x,y),vs_pool=interval(x-J['pooled'],y),R1=float(100.*(x==1).mean()))
                       for k,x in J.items()}
    out['discount']={k:[interval(x,y) for x in t.cat(z).numpy().T] for k,z in loss.items()}
    ap={k:r[:,col].numpy() for k,r in rows.items()}
    out['controls']={k+'_'+s:interval(ap[k]-ap[s],y) for k,s in [('photo','pooled'),('photo','shared'),
                  ('reverse','pooled'),('test','photo'),('test','reverse'),('cross','pooled'),('shared','pooled')]}
    out['inversions']=groups(j,names,rows,ranks,Y,L,P,Q,H,B,pi,T,['p376','test','reverse','photo','pooled','shared'])
    print(j,'gap',out['controls']['photo_shared'])
    out['kd']=replay(j,rows,ranks,L,Y)
    out.update(seconds=time.monotonic()-start,workers=9,peak=t.cuda.max_memory_allocated())
    save('view_agreement',j,out)


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    v=load()
    for j in '12':run(j,v)
    print('DONE')
