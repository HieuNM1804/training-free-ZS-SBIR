"""Check identities, compact indexing, fresh pixel scores and one-query A100 timings."""
from dual_lookup import Index,build,one,join,nbytes,probabilities,decode,gather
from direct_core import features,post,init,save,t,np,verified
from fill_choice_encode import Images,visual,load,paths
from pathlib import Path
import time


def full_index(b,T,k=16,half=True):
    z=[build(x,T,k,half) for x in b.split(512)]
    return Index(*[t.cat(items) for items in zip(*z)])


def formula(q,b,T):
    x=probabilities(q,T)
    p=probabilities(b,T)
    idx=build(b,T,half=False)
    m=join(x,idx,T,terms=True)
    a=t.zeros_like(x,dtype=t.bool).scatter_(1,x.topk(16,1).indices,True)
    c=t.zeros_like(p,dtype=t.bool).scatter_(1,decode(idx.ids),True)
    union=a[:,None]|c[None]
    r=~union
    n=r.sum(-1)
    v=x[:,None]*r
    w=p[None]*r
    pr=x[:,None]*p[None]
    no=(pr*union).sum(-1)
    av=no+v.sum(-1)*w.sum(-1)/n
    var1=(v-v.sum(-1,keepdim=True)/n[:,:,None]*r).square().sum(-1)
    var2=(w-w.sum(-1,keepdim=True)/n[:,:,None]*r).square().sum(-1)
    bound=(var1*var2).sqrt()
    delta=(av-x@p.T).abs()
    assert (delta<=bound+1e-12).all()
    px=p.masked_fill(~c,0.)
    px=px+(1-px.sum(1,keepdim=True))/(len(T)-16)*(~c)
    ea=x@px.T+(x*a)@(p-px).T
    err=[float((y-z).abs().max()) for y,z in ((no,m['no_tail']),(av,m['test']),(ea,m['ea']))]
    assert max(err)<1e-11
    return dict(errors=err,bound_ratio=float((delta/bound).max()),samples=delta.numel())


def pixels(j,v,T,Q,idx):
    _,g,_,q,_=paths('sketchy_'+j)
    def read(files,i):
        ds=Images([files[k] for k in i])
        return visual(v,t.stack([ds[k] for k in range(len(i))]).cuda())
    def score(u,w):
        x=read(q,u)[1]
        b=read(g,w)[2]
        return one(x,build(b,T),T)
    n=12
    iq=np.linspace(0,len(q)-1,n,dtype=int).tolist()
    ie=((np.linspace(0,len(g)-1,n,dtype=int)+9)%len(g)).tolist()
    ref=one(Q[iq],idx,T)
    high=ref.argmax(1).tolist()
    a=t.stack([score([i],[k])[0,0] for i,k in zip(iq,ie)])
    b=score(iq,ie)
    c=score(iq[::-1]+iq[:3],high+ie[::-1]+ie)
    d=score(iq,high+ie)
    e=score(iq[::-1]+iq,ie)
    err=[a-b.diag(),b-ref[:,ie],b-c[:n,n:2*n].flip([0,1]),b-c[:n,2*n:].flip(0),b[:3]-c[n:,2*n:],
         b-d[:,n:],d-ref[:,high+ie],b-e[n:],b-e[:n].flip(0)]
    mx=[float(u.abs().max()) for u in err]
    return dict(errors=mx,strict_higher=int((ref.max(1).values>ref[:,ie].diag()).sum()),
                pairs=n,passes=bool(max(mx)<2e-4),tol=2e-4)


def bench(F,H,Q,B,T,idx):
    P=probabilities(idx.image,T).half()
    P32=P.float()
    wide=full_index(B,T,k=273)[2:]
    mid=tuple(x[:,:256].contiguous() for x in wide)
    small=idx[2:]
    hf=H.half()
    def recompute(x):
        u=probabilities(x,T)
        return t.cat([u@probabilities(b,T).T for b in idx.image.split(2048)],1)
    def sparse(x,k):
        return gather(probabilities(x,T),k)
    tests={'fp16':lambda i:F[i:i+1].half()@hf.T,
           'dual':lambda i:one(Q[i:i+1],idx,T),
           'full16':lambda i:probabilities(Q[i:i+1],T).half()@P.T,
           'full32':lambda i:probabilities(Q[i:i+1],T)@P32.T,
           'recompute':lambda i:recompute(Q[i:i+1]),
           'small':lambda i:sparse(Q[i:i+1],small),
           'mid':lambda i:sparse(Q[i:i+1],mid),
           'equal':lambda i:sparse(Q[i:i+1],wide)}
    # Every configuration receives the same single-query sequence, rotated order.
    runs={k:[] for k in tests}
    rng=np.random.default_rng(42)
    seq=rng.choice(len(Q),size=55,replace=False)
    for step,i in enumerate(seq):
        for k in rng.permutation(list(tests)):
            start,end=[t.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            z=tests[k](int(i))
            end.record()
            end.synchronize()
            assert z.shape==(1,len(B)) and z.isfinite().all()
            if step>=5:runs[k].append(start.elapsed_time(end))
    store={'fp16':(hf,),'dual':idx,'full16':(P,),'full32':(P32,),'recompute':(idx.image,),
           'small':small,'mid':mid,'equal':wide}
    return dict(bytes_per_photo={k:nbytes(v)//len(B) for k,v in store.items()},
                ms={k:np.percentile(v,[10,50,90]).tolist() for k,v in runs.items()},
                dictionary_bytes=nbytes((T,)),trials=50,warm=5)


@t.inference_mode()
def run(j,v):
    F,H,Q,B,T,V,hashes=features(j)
    a=formula(Q[:17].double(),B[:19].double(),T.double())
    print(j,'closed form',a)
    idx=full_index(B,T)
    pix=pixels(j,v,T,Q,idx)
    print(j,'pixels',pix)
    speed=bench(F,H,Q,B,T,idx)
    print(j,'ms',speed)
    save('dual_lookup_check',j,dict(hashes=hashes,identity=a,pixel=pix,time=speed,
          device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    v=load()
    for j in '12':run(j,v)
    print('DONE')
