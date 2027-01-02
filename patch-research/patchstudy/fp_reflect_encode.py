"""Only the sketch and its reflection. Cache second view inside the runtime."""
import hashlib,time
from pathlib import Path
from without_fp31 import Readouts,load,paths,Images,data
from direct_core import init,save,verified,t,np


def tokens(model,x):
    a,v=model.read(model.stem(x))
    f=model.message(model.pool(a,v))
    return t.cat([f[:,None],model.message(v)],1)


def read(model,x):
    a,b=tokens(model,t.cat([x,x.flip(2)],0)).chunk(2)
    gray=x.float().mean(-1)
    # A patch is inked if it contains any pixel darker than midgray.
    ink=gray.reshape(-1,7,32,7,32).amin((2,4)).reshape(-1,49)<128.
    return a,b,ink


@t.inference_mode()
def run(j,model):
    t0=time.monotonic()
    files=paths('sketchy_'+j)[3]
    raw='ce_tokens'+j+'.npy'
    mirror='mirror'+j+'.npy'
    sha={n:verified((n,k)) for n,k in [(raw,'ce_tokens'),(mirror,'mirror_encode')]}
    old=np.load(raw,mmap_mode='c')
    second=np.load(mirror)[:,0]
    out=Path('fp_reflect'+j+'.npy')
    mask=Path('fp_ink'+j+'.npy')
    assert not out.exists() and not mask.exists()
    arr=np.lib.format.open_memmap(out,mode='w+',dtype='<f4',shape=old.shape)
    assert old.shape==(len(files),50,512)
    h=hashlib.sha256()
    err=t.zeros(3,device='cuda')
    n=0
    masks=[]
    for u in data.threaded_batches(Images(files),128,10,True):
        h.update(u.numpy())
        x=u.cuda(non_blocking=True)
        orig,v,m=read(model,x)
        if not n:
            one=read(model,x[:1])
            single=max(float((s[:1]-r).abs().max()) for s,r in zip((orig,v),one[:2]))
            assert t.equal(m[:1],one[2]) and single<2.e-4
        e=n+len(x)
        diff=(orig-t.as_tensor(old[n:e],device=x.device)).abs()
        check=t.stack([diff[:,0].max(),diff[:,1:].max(),
                  (v[:,0]-t.as_tensor(second[n:e],device=x.device)).abs().max()])
        err=t.maximum(err,check)
        assert t.isfinite(v).all() and (v.norm(dim=-1)-1).abs().max()<1.e-5
        arr[n:e]=v.cpu().numpy()
        masks.append(m.cpu().numpy())
        n=e
        if n%4096==0:print(j,n,err.tolist(),flush=True)
    arr.flush()
    del arr
    np.save(mask,np.concatenate(masks))
    assert n==len(files) and float(err.max())<2.e-4
    assert h.hexdigest() in Path('ce_tokens.log').read_text()
    with out.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    mh=hashlib.sha256(mask.read_bytes()).hexdigest()
    print(j,out.name,digest,mask.name,mh,flush=True)
    save('fp_reflect_encode',j,dict(n=n,prior=sha,rgb=h.hexdigest(),sha=digest,mask=mh,
        max_abs=err.tolist(),single=single,seconds=time.monotonic()-t0,workers=10,
        device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    model=Readouts(load())
    for j in '12':run(j,model)
    print('DONE')
