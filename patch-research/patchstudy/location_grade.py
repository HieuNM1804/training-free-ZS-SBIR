"""Frozen photo proposals and matched sketch location, class labels only after scoring."""
from direct_core import features,post,labels,init,save,t,np,verified,interval
from stroke_erase import load,paths,Images
from fill_choice_encode import visual
from location_test import permits,nominate,uplift,TAGS,pixels
from template_retention import report
from direct_verify import replay
from ranking_depth import measure
from inversion_change import groups
from error_triad import tags
import time


def check(v,j,T,Q,P,packed,M,n=12):
    _,g,_,q,_=paths('sketchy_'+j)
    def read(files,ids):
        ds=Images([files[k] for k in ids])
        return t.stack([ds[k] for k in range(len(ids))]).cuda()
    def fn(iq,ie):
        x,mask=pixels(v,read(q,iq),T)
        p=post(visual(v,read(g,ie))[2].double(),T)
        return uplift(x,p,nominate(p),dict(test=mask))[1]['test'],mask
    iq=np.linspace(0,len(q)-1,n,dtype=int).tolist()
    x=post(Q[iq].double(),T)
    base,d=uplift(x,P,packed,dict(test=M[iq]))
    ref=d['test']
    best=ref.argmax(1).tolist()
    inc=(ref-base).amax(1)
    raw=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).astype(int)
    nextbest=(ref-base).scatter(1,ref.argmax(1,keepdim=True),-1).argmax(1).tolist()
    ie=[k if ref[i,k]>base[i,k] else int(raw[i]) for i,k in enumerate(nextbest)]
    items=[fn([i],[k]) for i,k in zip(iq,ie)]
    a=t.stack([v0[0][0,0] for v0 in items])
    masks=t.cat([v0[1] for v0 in items])
    b,check1=fn(iq,ie)
    c,check2=fn(iq[::-1]+iq[:3],best+ie[::-1]+ie)
    d,_=fn(iq,best+ie)
    e,_=fn(iq[::-1]+iq,ie)
    err=[a-b.diag(),b-ref[:,ie],b-c[:n,n:2*n].flip([0,1]),b-c[:n,2*n:].flip(0),b[:3]-c[n:,2*n:],
         b-d[:,n:],d-ref[:,best+ie],b-e[n:],b-e[:n].flip(0)]
    mx=[float(x.abs().max()) for x in err]
    print('pixels',j,max(mx),int((inc>0).sum()))
    assert max(mx)<2e-4
    return dict(errors=mx,strict_higher=int((ref.max(1).values>ref[:,ie].diag()).sum()),pairs=n,
                changed=int((ref[:,ie].diag()>base[:,ie].diag()).sum()),peak=float(inc.max()),
                mask_differences=[int((masks!=z).sum()) for z in [check1,check2[:n].flip(0),M[iq]]])


def audit(names,match,qrank,rows,j,Y):
    ids,sha=tags(names,Y.device)
    has=ids[Y]>=0
    col=int(j)-1
    ix=t.arange(len(Y),device=Y.device)
    y=Y.cpu().numpy()
    rank=qrank[ix,ids[Y].clamp_min(0)]
    diagnostic={}
    for name,m in dict(outside=has&(rank>32),mid=has&(rank>32)&(rank<=512),tail=has&(rank>512),head=has&(rank<=32)).items():
        keep=m.cpu().numpy()
        results={}
        for k in TAGS:
            picked=match[k][ix,ids[Y].clamp_min(0)]
            results[k]=[int((picked&m).sum()),*interval(100.*picked[m].cpu().numpy(),y[keep])]
        diagnostic[name]=dict(n=int(m.sum()),rate=results,
            delta=interval((rows['test']-rows['p376'])[keep,col].numpy(),y[keep]))
    return dict(mapping=sha,recovery=diagnostic)


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    F,H,Q,B,T,V,hashes=features(j)
    T=T.double()
    P=post(B.double(),T)
    packed=nominate(P)
    fn='erase'+j+'.npz'
    hashes[fn]=verified((fn,'stroke_erase'))
    with np.load(fn) as o:
        E=t.tensor(o['removed'],device=T.device)
        A=t.tensor(o['active'],device=T.device)
    fn='open'+j+'.npz'
    hashes[fn]=verified((fn,'open_encode'))
    with np.load(fn) as src:
        Z=t.tensor(src['q'][:,0],device=T.device)
        Z[src['mass'][:,0]==0]=Q[src['mass'][:,0]==0]
    result={k:t.empty(len(Q),len(T),device=T.device,dtype=t.bool) for k in TAGS}
    for i in range(0,len(Q),48):
        sl=slice(i,i+48)
        w=permits(post(Q[sl].double(),T),V[sl,1:].cuda(),E[sl],A[sl],T)
        for k,s in w.items():result[k][sl]=s
        if i%3072==0:print(j,'permits',i,round(time.monotonic()-start,1))
    del E
    counts={k:[float(x.sum(1).double().mean()),int(x.sum(1).median()),int((~x.any(1)).sum())] for k,x in result.items()}
    print(j,'counts',counts)
    ck=check(v,j,T,Q,P,packed,result['test'])
    names,L,Y,pi=labels(j)
    ranks={}
    rows={}
    parts=[]
    rank=t.empty(len(Y),len(T),device=T.device,dtype=t.int32)
    records=[]
    for i in range(0,len(Y),96):
        sl=slice(i,i+96)
        q=post(Q[sl].double(),T)
        rank[sl].scatter_(1,q.argsort(dim=1,descending=True,stable=True),
              t.arange(1,len(T)+1,device=T.device,dtype=t.int32).expand_as(q))
        base,d=uplift(q,P,packed,{k:z[sl] for k,z in result.items()})
        d.update(fp=F[sl]@H.T,p376=base,two=((q+post(Z[sl].double(),T))*.5)@P.T)
        for k,s in d.items():
            a,r=measure(s[:,pi],L,Y[sl],True)
            if k not in ranks:ranks[k]=t.empty(len(Y),len(L),dtype=t.float32)
            rows.setdefault(k,[]).append(a)
            ranks[k][sl]=r
        pos=L[None]==Y[sl,None]
        inc=d['test'][:,pi]>base[:,pi]
        records.append(t.stack([((inc&ok).sum(1)/ok.sum(1)).double() for ok in [pos,~pos]],1).cpu())
        parts.append(t.stack([measure(t.where(z,d['test'][:,pi],base[:,pi]),L,Y[sl],False)[0][:,int(j)-1] for z in (pos,~pos)],1))
        if i%3840==0:print(j,'retrieval',i,round(time.monotonic()-start,1))
    out=report(j,names,rows,L,Y,ck,hashes)
    print(j,{k:round(r[0],3) for k,r in out['metrics'].items()})
    rows={k:t.cat(r) for k,r in rows.items()}
    out['diagnostic']=audit(names,result,rank,rows,j,Y)
    del rank,result
    y=Y.cpu().numpy()
    po,ne=t.cat(parts).T
    u,z=[rows[k][:,int(j)-1] for k in ['test','p376']]
    effects=[(po-z+u-ne)/2,(ne-z+u-po)/2]
    assert (effects[0]+effects[1]-u+z).abs().max()<1e-8
    out['credits']=[interval(r.numpy(),y) for r in effects]
    out['changed']=[interval(100*r.numpy(),y) for r in t.cat(records).T]
    out['inversions']=groups(j,names,rows,ranks,Y,L,P,Q,H,B,pi,T,['p376','test','order','shuffle','local'])
    print(j,'attribution',out['credits'],'target',out['inversions']['delta']['test']['photo_only'])
    out['kd']=replay(j,rows,ranks,L,Y)
    out.update(seconds=time.monotonic()-start,workers=9,counts=counts,extra=int(A.sum()))
    save('location_grade',j,out)


if __name__=='__main__':
    init()
    v=load()
    for j in '12':run(j,v)
    print('DONE')
