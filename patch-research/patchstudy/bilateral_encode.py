"""One unmodified input per photo. Store descriptors only inside the Colab runtime."""
from marginal_encode import Readouts,load,paths,Images,data,t,np,save,init,verified,Path,C,hashlib,time


def encode(m,raw,audit=False):
    a,v=m.read(m.stem(raw))
    n=len(raw)
    val=v.double().view(n,49,12,64)
    w=a.double().transpose(1,2).unsqueeze(-1)
    den=w.sum(1,keepdim=True)-w
    assert den.min()>1.e-9
    minus=m.message((((val*w).sum(1,keepdim=True)-w*val)/den).flatten(2).float())
    full=m.message(m.pool(a,v))
    patch=m.message(v)
    if audit:
        mask=t.eye(49,dtype=t.bool,device=raw.device)
        new=a[:4,:,None].masked_fill(mask[None,None],0)
        new/=new.sum(3,keepdim=True)
        actual=m.message((new@val[:4].float().transpose(1,2)).transpose(1,2).flatten(2))
        assert (minus[:4]-actual).abs().max()<2.e-5
    return full,patch,minus,a.mean(1)


def run(j,m):
    start=time.monotonic()
    _,files,_,_,_=paths('sketchy_'+j)
    name='photo'+j+'.npy'
    sha=verified((name,'gallery_fp'))
    ref=np.load(name).T
    dst=Path('bilateral'+j+'.npz')
    assert not dst.exists()
    rgb=hashlib.sha256()
    rows=[]
    for x in data.threaded_batches(Images(files),96,10,True):
        rgb.update(x.numpy())
        rows.append([v.cpu() for v in encode(m,x.cuda(non_blocking=True),True)])
    assert rgb.hexdigest()==C['coverage']['sketchy_'+j][2]
    f,p,h,w=[t.cat(z) for z in zip(*rows)]
    err=float(abs(f.numpy()-ref).max())
    assert err<2.e-4 and max(float((x.norm(dim=-1)-1).abs().max()) for x in (p,h))<1e-5
    np.savez(dst,p=p.numpy(),h=h.numpy(),w=w.numpy())
    with dst.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    print(j,'locked',digest,flush=True)
    save('bilateral_encode',j,dict(n=len(f),sha=digest,inputs={name:sha},rgb=rgb.hexdigest(),seed=42,
        error=err,seconds=time.monotonic()-start,workers=10,checkpoint=C['checkpoint'],
        device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    with t.inference_mode():
        m=Readouts(load())
        for j in '12':run(j,m)
    print('DONE')
