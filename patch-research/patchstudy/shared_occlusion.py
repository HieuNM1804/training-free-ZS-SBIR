"""Conditional stroke support. One independent photo and one sketch, no gradient."""
from stroke_erase import erase
from matched_grade import Interior,Images,variants,cv2,visual,load,paths,family
from direct_core import init,features,t,np,labels,interval,post,verified,save
from ranking_depth import measure
from direct_verify import replay
from pathlib import Path
import json,time


KEYS=tuple(k+'_'+kind for k in ('raw','four') for kind in ('base','sum','independent','joint'))


def score(x,u,removed,active,P,T,checks=False):
    # Map each active deletion back to its own sketch. One row per actual ink patch.
    i,k=t.where(active)
    n=active.sum(1,keepdim=True).double()
    assert n.min()>=1
    def mean(z):
        out=z.new_zeros(len(x),z.shape[1])
        return out.index_add_(0,i,z)/n
    z=((90*removed[i,k].double())@T.T).log_softmax(1)
    z-=mean(z)[i]
    sd=mean(z.square()).sqrt()
    result={}
    for tag,q in [('raw',post(x.double(),T)),('four',family(u,T)[1]['four'])]:
        v=sd*q
        r=q@P.T
        base=(n<=1)
        summed=v@P.T
        expected=(v.square()@P.T.square()).sqrt()
        cov=((z*q[i])@P.T).square_()
        joint=mean(cov).sqrt()
        assert float((joint-summed).max())<1.e-11
        if checks:
            for h in range(min(len(x),3)):
                if n[h]<2:continue
                for g in (0,len(P)-1):
                    t0=z[i==h]*(q[h]*P[g])
                    a=t0.sum(1).square().mean().sqrt()
                    b=t0.square().sum(1).mean().sqrt()
                    c=t0.square().mean(0).sqrt().sum()
                    err=t.stack([a-joint[h,g],b-expected[h,g],c-summed[h,g]]).abs().max()
                    assert float(err)<1.e-11
        result[tag+'_base']=r
        result[tag+'_sum']=t.where(base,r,summed)
        result[tag+'_independent']=t.where(base,r,expected)
        result[tag+'_joint']=t.where(base,r,joint)
    return result


def verify(j,model,x,u,removed,active,P,T,n=10):
    _,g,_,s,_=paths('sketchy_'+j)
    def calc(iq,ig):
        ds=Interior([s[k] for k in iq])
        raw,a,_=[t.stack(z).cuda() for z in zip(*(ds[i] for i in range(len(ds))))]
        v=variants(model,raw,a)
        z,r,mask,_=erase(model,raw)
        h,_,b,_=visual(model,t.stack([Images(g)[k] for k in ig]).cuda())
        d=score(z,v,r,mask,post(b.double(),T),T)
        return t.stack([d[k] for k in KEYS],1)
    iq=np.linspace(0,len(x)-1,n,dtype=int).tolist()
    ig=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    codes=score(x[iq],u[iq],removed[iq],active[iq],P,T,True)
    swap=score(x[iq],u[iq],removed[iq].flip(1),active[iq].flip(1),P[ig],T)
    err=max(float((codes[k][:,ig]-swap[k]).abs().max()) for k in KEYS)
    assert err<1.e-11
    ref=t.stack([codes[k] for k in KEYS],1)
    high=ref.argmax(2).flatten().tolist()
    k=len(high)
    solo=t.stack([calc([i],[h])[0,:,0] for i,h in zip(iq,ig)])
    b=calc(iq,ig)
    c=calc(iq[::-1]+iq[:3],high+ig[::-1]+ig)
    d=calc(iq,high+ig)
    e=calc(iq[::-1]+iq,ig)
    errors=[solo-b.diagonal(dim1=0,dim2=2).T,b-ref[:,:,ig],b-c[:n,:,k:k+n].flip([0,2]),
            b-c[:n,:,k+n:].flip(0),b[:3]-c[n:,:,k+n:],b-d[:,:,k:],d-ref[:,:,high+ig],
            b-e[n:],b-e[:n].flip(0)]
    mx=t.stack([z.abs().amax(0) if z.ndim==2 else z.abs().amax((0,2)) for z in errors]).amax(0)
    assert float(mx.max())<2.e-4,mx
    return dict(max_abs=dict(zip(KEYS,mx.tolist())),pairs=n,tol=2e-4,reorder=err,
                higher=(ref.amax(2)>ref[:,:,ig].diagonal(dim1=0,dim2=2).T).sum(0).tolist())


def freeze(j,v):
    _,H,Q,B,T,_,sha=features(j)
    T=T.double()
    P=post(B.double(),T)
    src='matched'+j+'.npy'
    file='erase'+j+'.npz'
    sha[src]=verified((src,'matched_encode'))
    sha[file]=verified((file,'stroke_erase'))
    u=t.as_tensor(np.load(src),device=T.device)
    with np.load(file) as z:
        X,A=[t.as_tensor(z[k],device=T.device) for k in ('removed','active')]
    ck=verify(j,v,Q,u,X,A,P,T)
    ck['singletons']=int((A.sum(1)==1).sum())
    print(j,'pixels',max(ck['max_abs'].values()),flush=True)
    S={k:P.new_empty(len(Q),len(H)) for k in KEYS}
    for i in range(0,len(Q),80):
        z=slice(i,i+80)
        d=score(Q[z],u[z],X[z],A[z],P,T)
        for k,s in d.items():S[k][z]=s
        if (i+80)%2400==0:print(j,i+80,round(time.monotonic()-CLOCK,1),flush=True)
    assert all(s.isfinite().all() for s in S.values())
    print(j,'frozen',flush=True)
    return S,sha,ck


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    S,sha,ck=freeze(j,v)
    names,L,Y,pi=labels(j)
    col=int(j)-1
    y=Y.cpu().numpy()
    rows,ranks={},{}
    for k,s in S.items():
        parts=[measure(w[:,pi],L,z,True) for w,z in zip(s.split(384),Y.split(384))]
        rows[k],ranks[k]=[t.cat(a) for a in zip(*parts)]
    del S,s
    maps={k:v[:,[col,col+2,4,5,11]].numpy() for k,v in rows.items()}
    means={k:v.mean(0).tolist() for k,v in maps.items()}
    print(j,'full',{k:round(v[0],4) for k,v in means.items()},flush=True)
    def prior(tag):
        old=tag+'_'+j+'.json'
        sha[old]=verified((old,tag))
        return json.loads(Path(old).read_bytes())['metrics']
    prev=prior('matched_grade')
    benchmark=prior('ink_contrast')
    ck['base_max']=max(float(abs(np.subtract(means[k+'_base'],prev['p376_'+k])).max()) for k in ('raw','four'))
    ck['sum_map']=abs(means['raw_sum'][0]-benchmark['test'][0])
    assert max(ck['base_max'],ck['sum_map'])<.001
    def contrast(a,b):
        d=maps[a]-maps[b]
        return dict(delta=[interval(x,y) for x in d.T],
             gain=interval(d[:,0].clip(0),y),cost=interval((-d[:,0]).clip(0),y),
             lost=int((d[:,0]<=-5).sum()),won=int((d[:,0]>=5).sum()))
    effects={k:{a:contrast(k+'_joint',k+'_'+a) for a in ('base','sum','independent')} for k in ('raw','four')}
    effects.update(joint_raw=contrast('four_joint','raw_base'),sum_four=contrast('four_sum','four_base'))
    kd=replay(j,rows,ranks,L,Y)
    save('shared_occlusion',j,dict(metrics=means,effects=effects,check=ck,kd=kd,
        inputs=sha,seconds=time.monotonic()-start,workers=len(rows),
        device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    CLOCK=time.monotonic()
    init()
    cv2.setNumThreads(1)
    v=load()
    for j in '12':run(j,v)
    print('DONE')
