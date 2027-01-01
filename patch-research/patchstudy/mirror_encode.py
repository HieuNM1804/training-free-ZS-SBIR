"""One horizontal reflection of each original query. No other image is needed."""
from ce_readouts import encode
from gallery import load,data,Images,paths
from direct_core import init,save,t,np,verified
from pathlib import Path
import hashlib,time


@t.inference_mode()
def run(v,j):
    t0=time.monotonic()
    a='ce_tokens'+j+'.npy'
    b='p376_ce'+j+'.npz'
    ref=[verified((a,'ce_tokens')),verified((b,'ce_language'))]
    files=paths('sketchy_'+j)[3]
    f=t.tensor(np.load(a,mmap_mode='r')[:,0],device='cuda')
    q=t.tensor(np.load(b)['q'],device='cuda')
    mu,sd=[t.tensor(z,device='cuda')[:,None,None] for z in (data.CLIP_MEAN,data.CLIP_STD)]
    n=0
    err=0.
    out=[]
    for raw in data.threaded_batches(Images(files),128,10,True):
        x=raw.cuda(non_blocking=True).permute(0,3,1,2).float().contiguous()/255
        x=(x-mu)/sd
        full=t.cat([x,x.flip(-1)])
        u,r=encode(v,full)[:2]
        z=t.stack([u,r],1)
        m,w=z.chunk(2)
        if n==0:
            alone=t.stack(encode(v,x[:1].flip(-1))[:2],1)
            check=float((w[:1]-alone).abs().max())
            assert check<1e-4
        sl=slice(n,n+len(x))
        err=max(err,float((m-t.stack([f[sl],q[sl]],1)).abs().max()))
        assert err<1e-4
        out.append(w)
        n+=len(x)
        if n%6144==0:print(j,n,err)
    assert n==len(q)
    cache=Path('mirror'+j+'.npy')
    assert not cache.exists()
    np.save(cache,t.cat(out).cpu().numpy())
    sha=hashlib.sha256(cache.read_bytes()).hexdigest()
    print(j,'mirror',sha)
    save('mirror_encode',j,dict(sha=sha,n=n,ref=ref,err=err,alone=check,seconds=time.monotonic()-t0,
         workers=10,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    model=load()
    for j in '12':run(model,j)
    print('DONE')
