"""Fixed CLS-query readout with intact or position-blind photo patches."""
from arrange_encode import read,data,load,paths,Images
from direct_core import init,verified,save,t,np
import torch.nn.functional as fn
from pathlib import Path
import time,hashlib


def fixed(v,patch):
    cls=(v.class_embedding+v.positional_embedding[0]).expand(len(patch),1,-1)
    seq=v.ln_pre(t.cat([cls,patch],dim=1)).transpose(0,1)
    init=seq[:1]
    blocks=v.transformer.resblocks
    for i in range(11):seq=blocks[i](seq)
    b=blocks[11]
    x=b.ln_1(seq[1:])
    a=seq[:1]+b.attn(b.ln_1(init),x,x,need_weights=False)[0]
    a=a+b.mlp(b.ln_2(a))
    return fn.normalize(v.ln_post(a[0])@v.proj)


@t.inference_mode()
def run(v,j):
    t0=time.monotonic()
    source='p376_ce'+j+'.npz'
    ref=verified((source,'ce_language'))
    B=t.tensor(np.load(source)['g'],device='cuda')
    mu,sd=[t.tensor(z,device='cuda')[:,None,None] for z in (data.CLIP_MEAN,data.CLIP_STD)]
    pos=v.positional_embedding[1:]
    white=v.conv1(((t.ones_like(mu)-mu)/sd)[None].expand(1,-1,224,224)).flatten(2).transpose(1,2)+pos.mean(0)
    wq=read(v,white)
    wg=fixed(v,white)
    out=[]
    err=0.
    n=0
    for raw in data.threaded_batches(Images(paths('sketchy_'+j)[1]),112,10,True):
        x=raw.cuda(non_blocking=True).permute(0,3,1,2).float().contiguous()/255
        z=v.conv1((x-mu)/sd).flatten(2).transpose(1,2)
        b,u=fixed(v,t.cat([z+pos,z+pos.mean(0)])).chunk(2)
        err=max(err,(b-B[n:n+len(z)]).abs().max().item())
        if n==0:
            check=(u[:1]-fixed(v,z[:1].flip(1)+pos.mean(0))).abs().max().item()
            print('check',check,err)
            assert check<1e-4
        n+=len(z)
        assert err<1e-4
        out.append(u)
        if len(out)%64==0:print(n,time.monotonic()-t0)
    assert n==len(B)
    f=Path('layout_photo'+j+'.npz')
    assert not f.exists()
    np.savez(f,x=t.cat(out).cpu().numpy(),wq=wq.cpu().numpy(),wg=wg.cpu().numpy())
    sha=hashlib.sha256(f.read_bytes()).hexdigest()
    print('cache',j,sha)
    save('layout_photo',j,dict(n=n,sha=sha,ref=ref,replay=err,invariance=check,seconds=time.monotonic()-t0,
         device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),workers=10))


if __name__=='__main__':
    init()
    model=load()
    for j in '12':run(model,j)
    print('DONE')
