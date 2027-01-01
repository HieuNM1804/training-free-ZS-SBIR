"""Control within-patch detail and position independently on the same sketch."""
from gallery import load,data,paths,Images
from direct_core import t,np,init,save,verified
from pathlib import Path
import torch.nn.functional as fn
import hashlib,time


def read(v,patch):
    cls=(v.class_embedding+v.positional_embedding[0]).expand(len(patch),1,-1)
    seq=v.ln_pre(t.cat([cls,patch],dim=1)).transpose(0,1)
    blocks=v.transformer.resblocks
    for i in range(11):seq=blocks[i](seq)
    b=blocks[11]
    x=b.ln_1(seq)
    a=seq[:1]+b.attn(x[:1],x[1:],x[1:],need_weights=False)[0]
    a=a+b.mlp(b.ln_2(a))
    return fn.normalize(v.ln_post(a[0])@v.proj)


def encode(v,x,check=False):
    fine=v.conv1(x).flatten(2).transpose(1,2)
    avg=fn.avg_pool2d(x,32,32)
    coarse=fn.linear(avg.flatten(2).transpose(1,2),v.conv1.weight.sum((2,3)))
    pos=v.positional_embedding[1:]
    none=pos.mean(0)
    stacked=t.cat([fine+pos,fine+none,coarse+pos,coarse+none],dim=0)
    y=read(v,stacked).chunk(4)
    err=[]
    if check:
        # The RGB average at each cell is an algebraic check of the expected conv1.
        alt=v.conv1(avg.repeat_interleave(32,2).repeat_interleave(32,3)).flatten(2).transpose(1,2)
        err.append(float((alt-coarse).abs().max()))
        for i,f in [(1,fine),(3,coarse)]:
            z=read(v,f[:4].flip(1)+none)
            err.append(float((z-y[i][:4]).abs().max()))
        alone=read(v,fine[:1]+pos)
        err.append(float((alone-y[0][:1]).abs().max()))
        print('conv, invariant permutation, single',err)
        assert err[0]<3e-4 and max(err[1:])<2e-4
    return t.stack(y,1),err


@t.inference_mode()
def run(v,j):
    verified(('p376_ce'+j+'.npz','ce_language'))
    q=t.tensor(np.load('p376_ce'+j+'.npz')['q'],device='cuda')
    _,_,_,files,_=paths('sketchy_'+j)
    mu,sd=[t.tensor(x,device='cuda')[:,None,None] for x in (data.CLIP_MEAN,data.CLIP_STD)]
    a=[]
    start=time.monotonic()
    n=0
    for raw in data.threaded_batches(Images(files),128,10,True):
        rgb=raw.cuda(non_blocking=True).permute(0,3,1,2).float().contiguous()/255
        x,err=encode(v,(rgb-mu)/sd,n==0)
        if not n:checks=err
        n+=len(raw)
        a.append(x)
        if n%3072==0:print(j,n,round(time.monotonic()-start,2))
    x=t.cat(a)
    e=(x[:,0]-q).abs().max().item()
    print('Q replay',e)
    assert n==len(q) and e<2e-4
    f=Path('arrange'+j+'.npy')
    assert not f.exists()
    np.save(f,x.cpu().numpy())
    digest=hashlib.sha256(f.read_bytes()).hexdigest()
    print(j,'arrangement',digest)
    save('arrange_encode',j,dict(device=t.cuda.get_device_name(),workers=10,n=n,
        sha=digest,checks=checks,max_error=e,seconds=time.monotonic()-start,peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    v=load()
    for j in '12':run(v,j)
    print('DONE')
