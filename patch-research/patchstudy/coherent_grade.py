"""Do word probabilities supported by coherent displacements improve sketch retrieval?"""
from coherent_encode import encode,signs,load,paths,Images
from fill_choice_encode import visual
from direct_core import features,post,labels,init,save,t,np,verified,interval
from direct_verify import replay
from template_retention import report
from ranking_depth import measure
from inversion_change import groups
from error_triad import tags
import time


def residual(c,d):
    z=(c-d).clamp_min_(0)
    tv=z.sum(1,keepdim=True)
    assert float((1-t.minimum(c,d).sum(1)-tv[:,0]).abs().max())<1e-10
    return t.where(tv==0,c,z/tv.clamp_min(1.e-280)),tv[:,0]


def adjusted(v,T,p=None):
    c,d,u=[post(x,T) for x in v.unbind(1)]
    z,cd=residual(c,d)
    if p is None:return z
    null,du=residual(d,u)
    orig,pd=residual(p,d)
    order=t.empty_like(c).scatter_(1,c.argsort(dim=1,descending=True,stable=True),
                                   z.sort(dim=1,descending=True).values)
    checks=t.stack([cd,du,pd,(z>0).sum(1),(c.argmax(1)==z.argmax(1)).double(),
                    (p.argmax(1)==z.argmax(1)).double(),(p.argmax(1)==c.argmax(1)).double()],1)
    return dict(p376=p,shift=c,broken=d,test=z,rank=order,null=null,orig=orig),checks


def verify(j,v,T,Q,U,n=12):
    _,g,_,s,_=paths('sketchy_'+j)
    field=signs(T.device)
    def read(files,ids):
        ds=Images([files[k] for k in ids])
        return t.stack([ds[k] for k in range(len(ids))]).cuda()
    def calc(iq,ig):
        q=post(visual(v,read(s,iq))[1].double(),T)
        x=encode(v,read(g,ig),field)[0]
        return q@adjusted(x,T).T
    iq=np.linspace(0,len(Q)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    q=post(Q[iq].double(),T)
    ref=t.cat([q@adjusted(a,T).T for a in U.split(512)],1)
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


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    F,H,Q,B,T,V,sha=features(j)
    T=T.double()
    P=post(B.double(),T)
    file='open'+j+'.npz'
    sha[file]=verified((file,'open_encode'))
    with np.load(file) as src:
        Z=t.tensor(src['q'][:,0],device=T.device)
        Z[src['mass'][:,0]==0]=Q[src['mass'][:,0]==0]
    file='shift'+j+'.npy'
    sha[file]=verified((file,'coherent_encode'))
    U=t.tensor(np.load(file),device=T.device)
    assert U.dtype==t.double and U.shape==(len(B),3,512)
    ck=verify(j,v,T,Q,U)
    print(j,'pixels',ck)
    names,L,Y,pi=labels(j)
    R=post(Q.double(),T)
    buf={}
    stats=[]
    for i in range(0,len(P),448):
        sl=slice(i,i+448)
        d,z=adjusted(U[sl],T,P[sl])
        stats.append(z)
        for k,p in d.items():
            if k not in buf:buf[k]=t.empty(len(Q),len(P),dtype=t.double,device=T.device)
            buf[k][:,sl]=R@p.T
        if i%4480==0:print(j,'index',i,round(time.monotonic()-start,2))
        del d,p
    rows,ranks={},{}
    for i in range(0,len(Y),384):
        sl=slice(i,i+384)
        scores={k:x[sl] for k,x in buf.items()}
        scores.update(fp=F[sl]@H.T,two=((R[sl]+post(Z[sl].double(),T))*.5)@P.T)
        for k,s in scores.items():
            a,r=measure(s[:,pi],L,Y[sl],True)
            if k not in ranks:ranks[k]=t.empty(len(Q),len(P),dtype=t.float32)
            rows.setdefault(k,[]).append(a)
            ranks[k][sl]=r
    del s,scores,buf,R
    out=report(j,names,rows,L,Y,ck,sha)
    print(j,'frozen',{k:round(r[0],3) for k,r in out['metrics'].items()})
    rows={k:t.cat(r) for k,r in rows.items()}
    m=t.cat(stats)
    out['photos']=dict(mean=m.mean(0).tolist(),min=m.amin(0).tolist(),max=m.amax(0).tolist())
    # Retention of the mapped name is inspected only after retrieval.
    ids,sha['mapping']=tags(names,T.device)
    own=ids[L[pi.argsort()]]
    ok=own>=0
    reads={}
    for i in range(0,len(P),448):
        sl=slice(i,i+448)
        d,_=adjusted(U[sl],T,P[sl])
        for k,p in d.items():
            target=p.gather(1,own[sl,None].clamp_min(0))
            rank=1+(p>target).sum(1,keepdim=True)
            info=t.cat([target,target>0,rank==1,(rank<=32)&(target>0)],1)
            reads.setdefault(k,[]).append(info[ok[sl]])
    out['usable']=int(ok.sum())
    out['recognition']={k:t.cat(a).double().mean(0).tolist() for k,a in reads.items()}
    print(j,'retained',out['photos']['mean'],out['recognition']['test'])
    out['inversions']=groups(j,names,rows,ranks,Y,L,P,Q,H,B,pi,T,['p376','test','rank','shift','orig','two'])
    print(j,'errors',out['inversions']['delta']['test']['photo_only'])
    out['kd']=replay(j,rows,ranks,L,Y)
    out.update(seconds=time.monotonic()-start,workers=9,peak=t.cuda.max_memory_allocated())
    save('coherent_grade',j,out)


if __name__=='__main__':
    init()
    v=load()
    for j in '12':run(j,v)
    print('DONE')
