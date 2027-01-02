"""Conditional field relocation within one drawing, with exact d^2 to ink."""
from closure_encode import Interior,worker,DataLoader,checksum,cv2,load,paths,data,encode,Path
from direct_core import init,save,t,np,verified
import hashlib,time

KEYS=('test','closed','inside','perm','mean','flat','patch','disk','thick')


def remap(x,d,pi=None,average=False):
    n,m=x.shape
    pos=t.arange(m,device=x.device)[None,:].expand(n,m)
    idx=d.argsort(dim=1,stable=True)
    order=d.gather(1,idx)
    first=t.ones_like(order,dtype=t.bool)
    first[:,1:]=order[:,1:]!=order[:,:-1]
    last=t.ones_like(first)
    last[:,:-1]=first[:,1:]
    lo=t.where(first,pos,0).cummax(1).values
    hi=t.where(last,pos,m).flip(1).cummin(1).values.flip(1)
    src=x.gather(1,idx)
    def put(y):
        return t.empty_like(x).scatter_(1,idx,y)
    other=idx.gather(1,lo+hi-pos)
    assert t.equal(d.gather(1,other),order)
    rev=put(x.gather(1,other))
    if not average:return rev
    new=pi[d[:,pi].argsort(dim=1,stable=True)]
    assert t.equal(d.gather(1,new),order)
    rand=put(x.gather(1,new))
    acc=t.nn.functional.pad(src.double().cumsum(1),(1,0))
    total=acc.gather(1,hi+1)-acc.gather(1,lo)
    mean=put((total/(hi-lo+1)).float())
    return rev,rand,mean


def fields(raw,a,d2):
    f=raw.amin(-1)==255
    g=.5*a*f
    closed=.5*(g==.5).float()
    n=len(g)
    w=f&(g<.5)
    x=(g-closed).flatten(1)
    d=d2.masked_fill(~w,-1).flatten(1)
    pi=t.tensor(np.random.default_rng(42).permutation(224*224),device=g.device)
    rev,perm,mean=remap(x,d,pi,True)
    pos=t.arange(224,device=x.device)//32
    cell=(7*pos[:,None]+pos[None,:]).flatten()
    patch=remap(x,50*d+cell)
    origin=x.sort(dim=1).values
    for y in (rev,perm,patch):assert t.equal(y.sort(dim=1).values,origin)
    flat=(x.double().sum(1)/w.sum((1,2)).clamp_min(1)).float()[:,None,None]*w
    b2=((1-a.double()).square()*d2).round()
    ball=(w&(d2>=16)&(b2<16)).float()*.5
    versions=t.stack([z.reshape_as(g) for z in (x,x*0,rev,perm,mean,flat,patch,ball)],1)
    assert not versions.amax(1)[~w].any()
    area=versions.double().mean((-1,-2))
    assert (area[:,2:7]-area[:,:1]).abs().max()<1e-7
    move=(versions[:,2:7]-versions[:,:1]).abs().double().mean((-1,-2))/(2*area[:,:1].clamp_min(1e-15))
    return versions+closed[:,None],t.stack([g.double().mean((1,2)),closed.double().mean((1,2))],1),move


def read(v,raw,a,d2):
    z,m,move=fields(raw,a,d2)
    x=raw.permute(0,3,1,2).contiguous().float()/255
    filled=x[:,None]*(1-z[:,:,None])
    thick=-t.nn.functional.max_pool2d(-x,3,stride=1,padding=1)
    both=t.cat([filled,thick[:,None]],1).flatten(0,1)
    mu,sd=[t.tensor(w,device=x.device)[:,None,None] for w in (data.CLIP_MEAN,data.CLIP_STD)]
    return encode(v,(both-mu)/sd)[1].reshape(len(raw),len(KEYS),512),m,move


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    ref='closure'+j+'.npz'
    sha=verified((ref,'closure_encode'))
    q0=t.tensor(np.load(ref)['q'][:,:2],device='cuda')
    area=np.load(ref)['mass']
    files=paths('sketchy_'+j)[3]
    h=hashlib.sha256()
    stream=DataLoader(Interior(files),batch_size=48,num_workers=10,worker_init_fn=worker,pin_memory=True,
                      multiprocessing_context='fork',prefetch_factor=2)
    out=[]
    n=0
    for batch in stream:
        h.update(batch[0].numpy())
        args=[x.cuda(non_blocking=True) for x in batch]
        r=read(v,*args)
        if n==0:
            err=float((r[0][0]-read(v,*[x[:1] for x in args])[0][0]).abs().max())
            assert err<1e-4
        out.append(r)
        n+=len(r[0])
        if n%3072==0:print(j,n,round(time.monotonic()-start,1))
    z,m,move=[t.cat(p) for p in zip(*out)]
    assert h.hexdigest() in Path('ce_tokens.log').read_text() and n==len(q0)
    assert np.max(abs(m.cpu().numpy()-area))<1e-10
    replay=float((z[:,:2]-q0).abs().max())
    assert replay<1e-4
    path='open'+j+'.npz'
    assert not Path(path).exists()
    np.savez(path,q=z.cpu().numpy(),mass=m.cpu().numpy(),keys=KEYS)
    token=checksum(path)
    print(j,token)
    def moved(k):
        return dict(n=int(k.sum()),mean=move[k].mean(0).tolist(),median=move[k].median(0).values.tolist())
    save('open_encode',j,dict(sha=token,reference=sha,sketch=h.hexdigest(),keys=KEYS,
         replay=replay,alone=err,n=len(q0),seconds=time.monotonic()-start,workers=10,
         positive=moved(m[:,0]>m[:,1]),majority=moved(m[:,0]>2*m[:,1]),
         device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    v=load()
    for j in '12':run(j,v)
    print('DONE')
