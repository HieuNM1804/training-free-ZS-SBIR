"""Separate local white-pixel fill averages from already nonwhite strokes."""
from color_completion_encode import Inside,worker,DataLoader,checksum,cv2,load,paths,data,encode
from fill_location_encode import remap
from direct_core import t,np,save,init,verified
from pathlib import Path
import torch.nn.functional as fn
import hashlib,time


def averages(raw,a):
    g=a*.5
    f=raw.amin(-1)==255
    n=len(raw)

    def pool(z,mode):
        pad=16 if mode=='shift' else 0
        k=(224+2*pad)//32
        def blocks(u):
            w=fn.pad(u,(pad,)*4) if pad else u
            return w.reshape(n,k,32,k,32).transpose(2,3).reshape(n,k*k,1024)
        free=blocks(f)
        orig=blocks(z)
        p=orig
        if mode=='reverse':
            p=remap(orig.flatten(1),free.flatten(1)).reshape_as(orig)
        target=(p*free).double().sum(2,keepdim=True)
        mean=target/free.sum(2,keepdim=True).clamp_min(1)
        vals=t.where(free,mean.float(),orig)
        err=((vals*free).double().sum(2,keepdim=True)-target).abs().max()
        assert err<3.1e-5
        filled=vals.reshape(n,k,k,32,32).transpose(2,3).reshape(n,k*32,k*32)
        return filled[:,pad:pad+224,pad:pad+224]

    local,shift,rev=[pool(g,k) for k in ('grid','shift','reverse')]
    z=t.stack([g,local,shift,rev,g*f,g*~f],1)
    assert not ((z[:,1:4]-z[:,:1])*(~f[:,None])).any()
    assert (z[:,1:4].double().mean((-1,-2))-g.double().mean((-1,-2))[:,None]).abs().max()<1.e-7
    assert t.equal(z[:,4]+z[:,5],g) and z.min()>=0 and z.max()<=.5
    return z


def read(v,raw,a):
    z=averages(raw,a)
    x=raw.permute(0,3,1,2).contiguous().float()/255
    filled=(x[:,None]*(1-z[:,:,None])).flatten(0,1)
    mu,sd=[t.tensor(w,device=x.device)[:,None,None] for w in (data.CLIP_MEAN,data.CLIP_STD)]
    return encode(v,(filled-mu)/sd)[1].reshape(len(raw),6,512),z.mean((-1,-2))


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    ref='fill_location'+j+'.npz'
    sha=verified((ref,'fill_location_encode'))
    Q=t.tensor(np.load(ref)['q'][:,0],device='cuda')
    files=paths('sketchy_'+j)[3]
    h=hashlib.sha256()
    stream=DataLoader(Inside(files),batch_size=64,num_workers=10,worker_init_fn=worker,pin_memory=True,
                      multiprocessing_context='fork',prefetch_factor=2)
    out=[]
    stats=[]
    n=0
    for raw,a in stream:
        h.update(raw.numpy())
        x=raw.cuda(non_blocking=True)
        a=a.cuda(non_blocking=True)
        z,m=read(v,x,a)
        if n==0:
            err=float((z[0]-read(v,x[:1],a[:1])[0][0]).abs().max())
            assert err<1e-4
        stats.append(m)
        out.append(z)
        n+=len(raw)
        if n%4096==0:print(j,n,round(time.monotonic()-start,1))
    z=t.cat(out)
    assert h.hexdigest() in Path('ce_tokens.log').read_text() and n==len(Q)
    replay=float((z[:,0]-Q).abs().max())
    assert replay<1e-4
    path='fill_mean'+j+'.npz'
    assert not Path(path).exists()
    m=t.cat(stats)
    np.savez(path,q=z[:,1:].cpu().numpy(),mass=m.cpu().numpy())
    token=checksum(path)
    print(j,token)
    pct=t.tensor([.05,.5,.95],device='cuda')
    save('fill_mean_encode',j,dict(sha=token,reference=sha,sketch=h.hexdigest(),
         replay=replay,alone=err,n=len(Q),seconds=time.monotonic()-start,workers=10,
         mean_mask=t.quantile(m,pct,dim=0).tolist(),empty=(m==0).sum(0).tolist(),
         device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    v=load()
    for j in '12':run(j,v)
    print('DONE')
