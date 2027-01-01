"""Discrete ray crossing evidence in a single sketch, no gallery access."""
from color_completion_encode import Images,worker,DataLoader,checksum,cv2,load,paths,data,encode,escape
from direct_core import t,np,save,init,verified
from pathlib import Path
import torch.nn.functional as fn
import hashlib,time


class Space(Images):
    def __getitem__(self,i):
        x=super().__getitem__(i)
        g=cv2.cvtColor(x.numpy(),cv2.COLOR_RGB2GRAY)
        return x,t.from_numpy(escape(g)[0]),t.from_numpy(g<128)


def odd(mask):
    # For each half-line, count starts of ink runs, then take parity.
    n,h,w=mask.shape
    x=t.arange(w,device=mask.device)[None,:]
    y=t.arange(h,device=mask.device)[:,None]
    def up(z):
        starts=z&~fn.pad(z[:,:-1],(0,0,1,0))
        return starts.cumsum(1,dtype=t.int32).bitwise_and(1)
    def rays(z):
        a=up(z)
        return a+up(z.flip(1)).flip(1)
    count=rays(mask)+rays(mask.transpose(1,2)).transpose(1,2)
    for dx in (y,h-1-y):
        loc=(x+dx).expand(n,-1,-1)
        slant=t.zeros((n,h,h+w-1),device=mask.device,dtype=t.bool)
        slant.scatter_(2,loc,mask)
        count+=rays(slant).gather(2,loc)
    return count.masked_fill(mask,0).float()/8


def verify_rays():
    x=np.zeros((4,19,19),bool)
    x[0,2:17,2:17]=1
    x[0,4:15,4:15]=0
    x[1]=x[0]
    x[1,6:13,6:13]=1
    x[1,7:12,7:12]=0
    x[2:]=np.random.default_rng(42).random((2,19,19))<.35
    pred=odd(t.tensor(x,device='cuda')).cpu().numpy()
    assert pred[0,9,9]==1 and pred[1,9,9]==0
    n=0
    for i,y,z in zip(*np.where(~x)):
        count=0
        for dy,dx in ((1,0),(0,1),(-1,0),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            b,c=y+dy,z+dx
            prev=False
            runs=0
            while 0<=b<19 and 0<=c<19:
                curr=x[i,b,c]
                if curr and not prev:runs+=1
                prev=curr
                b,c=b+dy,c+dx
            count+=runs%2
        assert pred[i,y,z]==count/8
        n+=1
    return n


def relocate(g,r,valid,random):
    n=len(g)
    def flat(z):return z.view(n,7,32,7,32).transpose(2,3).reshape(n,49,1024)
    f=flat(valid)
    v=flat(g)
    # Largest fill first, then valid zero entries, then invalid pixels.
    sorted_g=v.masked_fill(~f,-1).sort(-1,descending=True).values.clamp_min(0)
    def place(key):
        loc=key.expand_as(f).masked_fill(~f,2048).argsort(dim=-1,stable=True)
        z=t.zeros_like(v).scatter_(-1,loc,sorted_g)
        assert not z[~f].any() and t.equal(z.sort(-1,descending=True).values,sorted_g)
        return z.reshape(n,7,7,32,32).transpose(2,3).reshape_as(g)
    return place(flat(r)),place(random)


def render(v,raw,a,ink,random):
    g=.5*a*(raw.amin(-1)==255)
    r=odd(ink)
    main=g*r
    anti,perm=relocate(main,r,g>0,random)
    both=t.stack([g,main],1).double().sum((-1,-2))
    ratio=(both[:,1]/both[:,0].clamp_min(1e-12)).float()
    atten=g*ratio[:,None,None]
    assert (atten.double().mean((1,2))-main.double().mean((1,2))).abs().max()<1e-7
    fields=t.stack([main,atten,anti,perm,g*(1-r),g*.5,g],1)
    x=raw.permute(0,3,1,2).contiguous().float()/255
    filled=(x[:,None]*(1-fields[:,:,None])).flatten(0,1)
    mu,sd=[t.tensor(w,device=x.device)[:,None,None] for w in (data.CLIP_MEAN,data.CLIP_STD)]
    q=encode(v,(filled-mu)/sd)[1].reshape(len(raw),7,512)
    return q,2*both


def permutation():
    rng=np.random.default_rng(42)
    return t.tensor(np.stack([rng.permutation(1024) for _ in range(49)]),device='cuda')


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    ref='fill_mean'+j+'.npz'
    sha=verified((ref,'fill_mean_encode'))
    Q=t.tensor(np.load(ref)['q'][:,3],device='cuda')
    files=paths('sketchy_'+j)[3]
    h=hashlib.sha256()
    stream=DataLoader(Space(files),batch_size=48,num_workers=10,worker_init_fn=worker,pin_memory=True,
                      multiprocessing_context='fork',prefetch_factor=2)
    out=[]
    stats=[]
    n=0
    rand=permutation()
    for raw,a,ink in stream:
        h.update(raw.numpy())
        args=[x.cuda(non_blocking=True) for x in (raw,a,ink)]
        z,m=render(v,*args,rand)
        if n==0:
            err=float((z[0]-render(v,*[x[:1] for x in args],permutation())[0][0]).abs().max())
            assert err<1e-4
        stats.append(m)
        out.append(z)
        n+=len(raw)
        if n%3072==0:print(j,n,round(time.monotonic()-start,1))
    z=t.cat(out)
    assert h.hexdigest() in Path('ce_tokens.log').read_text() and n==len(Q)
    replay=float((z[:,-1]-Q).abs().max())
    assert replay<1e-4
    path='negative_space'+j+'.npz'
    assert not Path(path).exists()
    m=t.cat(stats)
    np.savez(path,q=z.cpu().numpy(),mass=m.cpu().numpy())
    token=checksum(path)
    print(j,token)
    pct=t.tensor([.05,.5,.95],device='cuda',dtype=m.dtype)
    use=m[:,0]>0
    save('negative_space_encode',j,dict(sha=token,reference=sha,sketch=h.hexdigest(),tests=verify_rays(),
         replay=replay,alone=err,n=len(Q),seconds=time.monotonic()-start,workers=10,
         h=t.quantile(m[use,1]/m[use,0],pct).tolist(),empty=int((~use).sum()),
         device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    print('synthetic',verify_rays())
    v=load()
    for j in '12':run(j,v)
    print('DONE')
