"""One sketch with six equal-intensity hues. Each photo supplies its own six weights."""
from gallery import C,Images,paths,load,data
from direct_core import init,save,t,np,verified
from enclosure import escape,verify,cv2
from ce_readouts import encode
from pathlib import Path
from torch.utils.data import DataLoader
import time,hashlib


class Inside(Images):
    def __getitem__(self,i):
        raw=super().__getitem__(i)
        g=cv2.cvtColor(raw.numpy(),cv2.COLOR_RGB2GRAY)
        a=escape(g)[0]
        return raw,t.from_numpy(a)


def worker(_):
    cv2.setNumThreads(1)
    t.set_num_threads(1)


def coefficients(raw):
    # All channel differences are exact integers. Split ties have zero weight.
    x=raw.double()
    h,hi=x.max(-1)
    l,lo=x.min(-1)
    m=x.sum(-1)-h-l
    def hist(i,v):
        return t.stack([((i==c)*v).sum((1,2)) for c in range(3)],1)
    w=t.cat([hist(hi,h-m),hist(lo,m-l)],1)
    assert w.min()>=0 and (w.sum(1)==(h-l).sum((1,2))).all()
    z=w.sum(1,keepdim=True)
    return t.where(z==0,t.full_like(w,1/6),w/z.clamp_min(1))


def draw(v,raw,a):
    t3=.25+.75*t.eye(3,device=a.device)
    hues=t.cat([t3,1-t3,t.full((1,3),.5,device=a.device)])
    x=raw.permute(0,3,1,2).contiguous().float()/255
    z=x[:,None]*(1-a[:,None,None]*(1-hues[None,:,:,None,None]))
    z=t.cat([x[:,None],z],1).flatten(0,1)
    mu,sd=[t.tensor(a,device=x.device)[:,None,None] for a in (data.CLIP_MEAN,data.CLIP_STD)]
    return encode(v,(z-mu)/sd)[1].reshape(len(raw),8,512)


def checksum(x):
    return hashlib.sha256(Path(x).read_bytes()).hexdigest()


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    ref='p376_ce'+j+'.npz'
    sha=verified((ref,'ce_language'))
    Q=t.tensor(np.load(ref)['q'],device='cuda')
    _,g,_,q,_=paths('sketchy_'+j)
    px=hashlib.sha256()
    weights=[]
    for raw in data.threaded_batches(Images(g),160,10,True):
        px.update(raw.numpy())
        weights.append(coefficients(raw.cuda(non_blocking=True)))
    assert px.hexdigest()==C['coverage']['sketchy_'+j][2]
    w=t.cat(weights)
    print('photos',j,len(w),time.monotonic()-start)
    h=hashlib.sha256()
    loader=DataLoader(Inside(q),batch_size=48,num_workers=10,worker_init_fn=worker,pin_memory=True,
                      multiprocessing_context='fork',prefetch_factor=2)
    out=[]
    coverage=[]
    n=0
    for raw,a in loader:
        h.update(raw.numpy())
        x=raw.cuda(non_blocking=True)
        a=a.cuda(non_blocking=True)
        assert a.min()>=0 and a.max()<=1
        z=draw(v,x,a)
        if n==0:
            err=float((z[0]-draw(v,x[:1],a[:1])[0]).abs().max())
            assert err<1e-4
        coverage.append(a.mean((1,2)))
        out.append(z)
        n+=len(raw)
        if n%3072==0:print(j,n,round(time.monotonic()-start,1))
    z=t.cat(out)
    assert h.hexdigest() in Path('ce_tokens.log').read_text() and n==len(Q)
    replay=float((z[:,0]-Q).abs().max())
    assert replay<1e-4 and w.shape==(len(g),6)
    path='color_completion'+j+'.npz'
    assert not Path(path).exists()
    np.savez(path,q=z[:,1:].cpu().numpy(),w=w.cpu().numpy())
    token=checksum(path)
    print(j,token)
    pct=t.tensor([.05,.5,.95],device='cuda')
    save('color_completion_encode',j,dict(sha=token,reference=sha,sketch=h.hexdigest(),photo=px.hexdigest(),
         replay=replay,alone=err,n=[len(Q),len(g)],seconds=time.monotonic()-start,workers=10,
         fraction=t.quantile(t.cat(coverage),pct).tolist(),
         color_tv=t.quantile(.5*(w-1/6).abs().sum(1),pct.double()).tolist(),
         device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    print('connectivity',verify())
    v=load()
    for j in '12':run(j,v)
    print('DONE')
