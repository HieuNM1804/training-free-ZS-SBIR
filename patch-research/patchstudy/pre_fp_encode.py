"""Exact fixed-prefix message before the 768 to 512 visual projection."""
from marginal_encode import *
from direct_ablation import main
from encoder import center
import torch.nn.functional as F


def pre(m,raw):
    a,v=m.read(m.stem(raw))
    z=m.pool(a,v)
    y=center(F.linear(z,m.W))*m.v.ln_post.weight
    return m.message(z),y


def run(j,m):
    start=time.monotonic()
    _,photos,_,sketches,_=paths('sketchy_'+j)
    results={}
    for side,ds,src,log in [('q',sketches,'ce_tokens','ce_tokens'),('g',photos,'photo','gallery_fp')]:
        name=src+j+'.npy'
        sha=verified((name,log))
        array=np.load(name,mmap_mode='c')
        ref=array[:,0] if side=='q' else array.T
        dst=Path('pre_fp_'+side+j+'.npy')
        assert not dst.exists()
        rgb=hashlib.sha256()
        rows=[]
        for b in data.threaded_batches(Images(ds),128,10,True):
            rgb.update(b.numpy())
            f,v=pre(m,b.cuda(non_blocking=True))
            rows.append(v.cpu())
        z=t.cat(rows)
        test=F.normalize(z.cuda()@m.v.proj,dim=1)
        err=float(abs(test.cpu().numpy()-ref).max())
        assert err<2.e-4
        assert rgb.hexdigest() in Path('ce_tokens.log').read_text() if side=='q' else rgb.hexdigest()==C['coverage']['sketchy_'+j][2]
        np.save(dst,z.numpy())
        with dst.open('rb') as inp:digest=hashlib.file_digest(inp,'sha256').hexdigest()
        results[side]=dict(rgb=rgb.hexdigest(),source=sha,sha=digest,error=err,n=len(z))
        print(j,side,len(z),digest,err,round(time.monotonic()-start,1),flush=True)
    save('pre_fp_encode',j,dict(checked=results,workers=10,seed=42,checkpoint=C['checkpoint'],
          seconds=time.monotonic()-start,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':main(run)
