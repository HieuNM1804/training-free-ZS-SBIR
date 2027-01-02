"""Recover the 49 additive terms that give the exact normalized fixed-query vector."""
from marginal_encode import *
from direct_ablation import main
from encoder import center
import torch.nn.functional as F


def pieces(m,raw):
    a,v=m.read(m.stem(raw))
    x=(a.transpose(1,2)[...,None]*v.view(len(v),49,12,64)).flatten(-2)
    def write(z):
        return (center(F.linear(z,m.W))*m.v.ln_post.weight)@m.v.proj
    c=write(x)
    c=c/c.sum(1).norm(dim=1)[:,None,None]
    f=m.message(m.pool(a,v))
    z=write(v)
    return f,c,z-z.mean(1,keepdim=True)


def run(j,m):
    start=time.monotonic()
    _,photos,_,sketches,_=paths('sketchy_'+j)
    results={}
    for side,ds,src,log in [('q',sketches,'ce_tokens','ce_tokens'),('g',photos,'photo','gallery_fp')]:
        name=src+j+'.npy'
        sha=verified((name,log))
        array=np.load(name,mmap_mode='c')
        ref=array[:,0] if side=='q' else array.T
        dst=Path('writes_'+side+j+'.npy')
        assert not dst.exists()
        out=np.lib.format.open_memmap(dst,mode='w+',dtype='<f4',shape=(len(ds),2,49,512))
        rgb=hashlib.sha256()
        seen=0
        err=t.zeros(3,device='cuda')
        for b in data.threaded_batches(Images(ds),128,10,True):
            rgb.update(b.numpy())
            f,c,z=pieces(m,b.cuda(non_blocking=True))
            i=seen+len(b)
            e=t.stack([(f-t.as_tensor(ref[seen:i],device='cuda')).abs().amax(),
                       (c.sum(1)-f).abs().amax(),z.mean(1).abs().amax()])
            err=t.maximum(err,e)
            out[seen:i]=t.stack([c,z],1).cpu().numpy()
            seen=i
        out.flush()
        del out
        assert seen==len(ds) and err.max()<2.e-4,err
        assert rgb.hexdigest() in Path('ce_tokens.log').read_text() if side=='q' else rgb.hexdigest()==C['coverage']['sketchy_'+j][2]
        with dst.open('rb') as inp:digest=hashlib.file_digest(inp,'sha256').hexdigest()
        results[side]=dict(rgb=rgb.hexdigest(),source=sha,sha=digest,error=err.tolist(),n=seen)
        print(j,side,seen,digest,err.tolist(),round(time.monotonic()-start,1),flush=True)
    save('write_encode',j,dict(checked=results,workers=10,seed=42,checkpoint=C['checkpoint'],
          seconds=time.monotonic()-start,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':main(run)
