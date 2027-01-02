"""Decompose one photo's FP descriptor into signed contributions under one global normalization."""
from bilateral_encode import Readouts,load,paths,Images,data,t,np,save,init,verified,Path,C,hashlib,time
from encoder import center
from fp_reflect_encode import tokens
import torch.nn.functional as F


def read(m,raw):
    a,v=m.read(m.stem(raw))
    z=m.pool(a,v)
    split=z.view(-1,12,64)
    w=m.W.T.reshape(12,64,768)
    vals=t.einsum('nhc,hcd->nhd',split,w)
    unit=(center(vals)*m.v.ln_post.weight)@m.v.proj
    fc=(center(F.linear(z,m.W))*m.v.ln_post.weight)@m.v.proj
    return unit/fc.norm(dim=1,keepdim=True).unsqueeze(1),m.message(z)


def run(j,m):
    start=time.monotonic()
    _,ds,_,_,_=paths('sketchy_'+j)
    name='photo'+j+'.npy'
    sha=verified((name,'gallery_fp'))
    dest=Path('heldout'+j+'.npy')
    assert not dest.exists()
    rgb=hashlib.sha256()
    rows=[]
    for x in data.threaded_batches(Images(ds),96,10,True):
        rgb.update(x.numpy())
        rows.append([z.cpu() for z in read(m,x.cuda(non_blocking=True))])
    assert rgb.hexdigest()==C['coverage']['sketchy_'+j][2]
    head,h=[t.cat(z) for z in zip(*rows)]
    err=float(abs(h.numpy()-np.load(name).T).max())
    recon=float((head.sum(1)-h).abs().max())
    assert max(err,recon)<2.e-5
    np.save(dest,head.numpy())
    with dest.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    print(j,'saved',digest,'error',err,recon,flush=True)
    save('heldout_encode',j,dict(n=len(h),sha=digest,inputs={name:sha},rgb=rgb.hexdigest(),seed=42,
        error=err,reconstruction=recon,seconds=time.monotonic()-start,workers=10,
        checkpoint=C['checkpoint'],device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    with t.inference_mode():
        m=Readouts(load())
        for j in '12':run(j,m)
    print('DONE')
