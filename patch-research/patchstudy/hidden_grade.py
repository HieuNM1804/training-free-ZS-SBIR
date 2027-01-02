"""Measure the information retained by the code. Materialize its estimates in RAM for evaluation."""
from hidden_words import elements,top,score,K,store,read
from direct_core import features,post,labels,init,save,t,np,verified,interval
from direct_verify import replay
from ranking_depth import measure
from template_retention import report
from fill_choice_encode import visual
from open_encode import Interior,load,paths,cv2
from gallery import Images
from pathlib import Path
from name_removal import laws
import time,json


def verify(j,v,T,P,Q,U,n=12):
    _,g,_,s,_=paths('sketchy_'+j)
    def calc(iq,ig):
        ds=Interior([s[k] for k in iq])
        raw,a,_=[t.stack(z).cuda() for z in zip(*(ds[i] for i in range(len(ds))))]
        gray=1-.5*a*(raw.amin(-1)==255)
        filled=raw*gray[:,:,:,None]
        variants=t.cat([raw,raw.flip(2),filled,filled.flip(2)],0)
        u=visual(v,variants)[1]
        b=visual(v,t.stack([Images(g)[i] for i in ig]).cuda())[2]
        d=elements(post(b.double(),T),T)[0]
        q=laws(*u.chunk(4),T)
        return t.stack([score(q[k],d) for k in ['p376','test']],1)
    iq=np.linspace(0,len(Q)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    ref=[]
    for z in P.split(448):
        d=elements(z,T)[0]
        ref.append(t.stack([score(q[iq],d) for q in (Q,U)],1))
    ref=t.cat(ref,2)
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
    print(j,'pixel',mx.tolist())
    assert float(mx.max())<2e-4
    return dict(max_abs=mx.tolist(),strict_higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist(),
         pairs=n,tol=2e-4)


def controls(j,rows,y):
    col=int(j)-1
    data={}
    for prefix in ('','one_'):
        a=prefix+'test'
        for k in ['flat','only','true','shuffle','diag','full']:
            b=prefix+k
            if b not in rows:continue
            delta=rows[a]-rows[b]
            data[a+'-'+b]=[interval(delta[:,i].numpy(),y) for i in [col,0,1,8,9,4,5]]
    return data


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    F,H,Q,B,T,V,sha=features(j)
    T=T.double()
    P=post(B.double(),T)
    for file,tag in [('mirror'+j+'.npy','mirror_encode'),('light'+j+'.npz','shared_light_encode'),
                     ('name_removal_'+j+'.json','name_removal')]:
        sha[file]=verified((file,tag))
    old=json.loads(Path(file).read_bytes())
    M=t.tensor(np.load('mirror'+j+'.npy')[:,1],device=T.device)
    with np.load('light'+j+'.npz') as z:
        blank=z['info'][:,0]==0
        Z,W=t.tensor(z['q'][:,12:],device=T.device).unbind(1)
    Z[blank],W[blank]=Q[blank],M[blank]
    q=t.empty(len(Q),len(T),dtype=t.double,device=T.device)
    u=t.empty_like(q)
    for i in range(0,len(Q),384):
        sl=slice(i,i+384)
        maps=laws(Q[sl],M[sl],Z[sl],W[sl],T)
        q[sl]=maps['p376']
        u[sl]=maps['test']
    del maps
    ck=verify(j,v,T,P,q,u)
    names,L,Y,pi=labels(j)
    perm=t.tensor(np.random.default_rng(42).permutation(len(T)),device=T.device)
    stats,buf={},{}
    # Transfer scores to host rather than building a dense, persistent photo table.
    for i in range(0,len(P),448):
        sl=slice(i,i+448)
        d,info=elements(P[sl],T,perm,True,B[sl])
        for k,w in info.items():stats.setdefault(k,[]).append(w.cpu())
        for prefix,x in [('',u),('one_',q)]:
            keep=top(x)
            e=x@d['flat'].T
            for k,m in d.items():
                if prefix and k=='diag':continue
                if k in ('only','flat'):s=e if k=='flat' else x@m.T
                else:s=e+keep@m.T
                assert (s>0).all()
                tag=prefix+k
                if tag not in buf:buf[tag]=t.empty(len(Q),len(P),dtype=t.double)
                buf[tag][:,sl]=s.cpu()
            if not i:
                # Compare to the literal sum over the sketch and photo lists.
                idx,values=read(store(P[:17]))
                r=(1-values.sum(1,keepdim=True))/(len(T)-K)
                for xx in (x[:11],):
                    a,iy=xx.topk(K,dim=1)
                    literal=(xx[:,idx]*values).sum(-1)+(1-xx[:,idx].sum(-1))*r.T
                    literal+=(a[:,None,:]*d['test'][:17].T[iy].transpose(1,2)).sum(-1)
                    err=float((literal-buf[prefix+'test'][:11,:17].cuda()).abs().max())
                    assert err<1e-11
                    ck[prefix+'literal']=err
        if i%4480==0:print(j,'codes',i,round(time.monotonic()-start,2))
        del d,m,keep,e,s
    rows,ranks={},{}
    for i in range(0,len(Y),384):
        sl=slice(i,i+384)
        scores={k:x[sl].cuda() for k,x in buf.items()}
        scores.update(fp=F[sl]@H.T,p376=q[sl]@P.T,full=u[sl]@P.T)
        for k,s in scores.items():
            a,r=measure(s[:,pi],L,Y[sl],True)
            if k not in ranks:ranks[k]=t.empty(len(Q),len(P),dtype=t.float32)
            rows.setdefault(k,[]).append(a)
            ranks[k][sl]=r
    del scores,s,buf
    out=report(j,names,rows,L,Y,ck,sha)
    for k,src in [('fp','fp'),('p376','p376'),('full','test')]:
        assert np.max(abs(np.array(out['metrics'][k])-old['metrics'][src]))<1e-7
    print(j,'frozen',{k:round(r[0],3) for k,r in out['metrics'].items()})
    rows={k:t.cat(r) for k,r in rows.items()}
    out['contrasts']=controls(j,rows,Y.cpu().numpy())
    out['completion']={k:dict(mean=t.cat(r).mean(0).tolist(),peak=t.cat(r).amax(0).tolist()) for k,r in stats.items()}
    print(j,'reconstruction',out['completion'],'gap',out['contrasts']['test-flat'][0])
    out['kd']=replay(j,rows,ranks,L,Y)
    out.update(seconds=time.monotonic()-start,workers=9,peak=t.cuda.max_memory_allocated())
    save('hidden_grade',j,out)


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    v=load()
    for j in '12':run(j,v)
    print('DONE')
