"""Matched grayscale assignments on white pixels of each individual input."""
from color_completion_encode import Inside,worker,DataLoader,checksum,cv2,load,paths,data,encode
from direct_core import t,np,save,init,verified
from pathlib import Path
import hashlib,time


def remap(x,f,perm=None):
    # Gather from the white pixels only. Reverse or sort by a fixed random key.
    n=x.shape[-1]
    pos=t.arange(n,device=x.device)
    ix=f.long().cumsum(-1)-1
    if perm is None:
        idx=t.where(f,pos,n+pos).argsort(-1)
        ix=(f.sum(-1,keepdim=True)-1-ix).clamp_min(0)
    else:
        idx=t.where(f,perm,n+pos).argsort(-1)
    chosen=idx.gather(-1,ix.clamp(0,n-1))
    return t.where(f,x.gather(-1,chosen),x)


def render(raw,a,perm):
    n=len(a)
    def blocks(z):
        return z.reshape(n,7,32,7,32).transpose(2,3).reshape(n,49,1024)
    def canvas(z):
        return z.reshape(n,7,7,32,32).transpose(2,3).reshape(n,224,224)
    g=.5*a
    free=raw.amin(-1)==255
    z=blocks(g)
    f=blocks(free)
    b=remap(z,f)
    r=remap(z,f,perm)
    d=remap(g.flatten(1),free.flatten(1)).reshape_as(g)
    flat=(g*free).double().sum((1,2))/free.sum((1,2)).clamp_min(1)
    u=t.where(free,flat.float()[:,None,None],g)
    loss=t.stack([g,canvas(b),canvas(r),u,d],1)
    sort=z.sort(-1).values
    assert t.equal(sort,b.sort(-1).values) and t.equal(sort,r.sort(-1).values)
    assert t.equal(g.flatten(1).sort(-1).values,d.flatten(1).sort(-1).values)
    delta=loss-g[:,None]
    assert not (delta*(~free[:,None])).any()
    assert delta.double().mean((-1,-2)).abs().max()<1e-7
    return loss,delta.abs().mean((-1,-2))


def render_read(v,raw,a,perm):
    mask,stats=render(raw,a,perm)
    x=raw.permute(0,3,1,2).contiguous().float()/255
    z=(x[:,None]*(1-mask[:,:,None])).flatten(0,1)
    mu,sd=[t.tensor(w,device=x.device)[:,None,None] for w in (data.CLIP_MEAN,data.CLIP_STD)]
    return encode(v,(z-mu)/sd)[1].reshape(len(raw),5,512),stats


def permutation():
    r=np.random.default_rng(42)
    return t.tensor(np.stack([r.permutation(1024) for _ in range(49)]),device='cuda')


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    ref='color_completion'+j+'.npz'
    sha=verified((ref,'color_completion_encode'))
    Q=t.tensor(np.load(ref)['q'][:,6],device='cuda')
    files=paths('sketchy_'+j)[3]
    h=hashlib.sha256()
    stream=DataLoader(Inside(files),batch_size=64,num_workers=10,worker_init_fn=worker,pin_memory=True,
                      multiprocessing_context='fork',prefetch_factor=2)
    out=[]
    checks=[]
    n=0
    perm=permutation()
    for raw,a in stream:
        h.update(raw.numpy())
        x=raw.cuda(non_blocking=True)
        a=a.cuda(non_blocking=True)
        z,m=render_read(v,x,a,perm)
        if n==0:
            err=float((z[0]-render_read(v,x[:1],a[:1],permutation())[0][0]).abs().max())
            assert err<1e-4
        checks.append(m)
        out.append(z)
        n+=len(raw)
        if n%4096==0:print(j,n,round(time.monotonic()-start,1))
    z=t.cat(out)
    assert h.hexdigest() in Path('ce_tokens.log').read_text() and n==len(Q)
    replay=float((z[:,0]-Q).abs().max())
    assert replay<1e-4
    path='fill_location'+j+'.npz'
    assert not Path(path).exists()
    m=t.cat(checks)
    np.savez(path,q=z.cpu().numpy(),change=m.cpu().numpy())
    token=checksum(path)
    print(j,token)
    pct=t.tensor([.05,.5,.95],device='cuda')
    save('fill_location_encode',j,dict(sha=token,reference=sha,sketch=h.hexdigest(),
         replay=replay,alone=err,n=len(Q),seconds=time.monotonic()-start,workers=10,
         mean_abs=t.quantile(m,pct,dim=0).tolist(),equal=(m==0).sum(0).tolist(),
         device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    v=load()
    for j in '12':run(j,v)
    print('DONE')
