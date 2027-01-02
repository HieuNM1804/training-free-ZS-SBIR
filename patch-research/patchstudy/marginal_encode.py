"""Leave one position out only in the last FP attention read. No image modification."""
from fp_reflect_encode import Readouts,tokens,load,paths,Images,data
from direct_core import init,save,verified,t,np
from pathlib import Path
from gallery import C
import time,hashlib


def remove(m,raw,check=False):
    a,v=m.read(m.stem(raw))
    n=len(v)
    # Exact normalization over all other patches for each head.
    val=v.double().view(n,49,12,64)
    w=a.double().transpose(1,2).unsqueeze(-1)
    total=(val*w).sum(1,keepdim=True)
    den=w.sum(1,keepdim=True)-w
    assert den.min()>1.e-9
    h=m.message(((total-w*val)/den).flatten(2).float())
    avg=a.mean(1)
    full=m.message(m.pool(a,v))
    standalone=m.message(v)
    cos=(standalone*full[:,None]).sum(-1)
    ids=t.stack([avg.argmax(1),avg.argmin(1),cos.argmax(1)],1)
    error=0.
    if check:
        mask=t.eye(49,dtype=t.bool,device=raw.device)
        new=a[:4,:,None].masked_fill(mask[None,None],0)
        new/=new.sum(3,keepdim=True)
        actual=m.message((new@val[:4].float().transpose(1,2)).transpose(1,2).flatten(2))
        error=float(abs(h[:4]-actual).max())
        assert error<2.e-5,error
    return h,ids,avg,full,error


def run(j,m):
    start=time.monotonic()
    _,_,_,files,_=paths('sketchy_'+j)
    name='ce_tokens'+j+'.npy'
    sha=verified((name,'ce_tokens'))
    old=np.load(name,mmap_mode='c')
    dst=Path('marginal'+j+'.npz')
    assert not dst.exists()
    rgb=hashlib.sha256()
    rows=[]
    seen=0
    err=[]
    for x in data.threaded_batches(Images(files),96,10,True):
        rgb.update(x.numpy())
        h,ids,avg,f,e=remove(m,x.cuda(non_blocking=True),True)
        d=float(abs(f.cpu().numpy()-old[seen:seen+len(x),0]).max())
        assert d<2.e-4
        rows.append((h.cpu(),ids.cpu(),avg.cpu()))
        seen+=len(x)
        err.append((d,e))
    assert rgb.hexdigest() in Path('ce_tokens.log').read_text() and seen==len(old)
    h,sel,w=[t.cat(z).numpy() for z in zip(*rows)]
    np.savez(dst,h=h,sel=sel,w=w)
    with dst.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    print(j,'locked',digest,flush=True)
    save('marginal_encode',j,dict(n=seen,sha=digest,inputs={name:sha},rgb=rgb.hexdigest(),seed=42,
        checks=np.max(err,axis=0).tolist(),seconds=time.monotonic()-start,workers=10,
        checkpoint=C['checkpoint'],device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    with t.inference_mode():
        m=Readouts(load())
        for j in '12':run(j,m)
    print('DONE')
