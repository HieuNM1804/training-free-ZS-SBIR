"""Symmetric translations and sign-reversed Fourier displacements, with exact common midpoints."""
from direct_core import t,np,verified,save,init
from fill_choice_encode import visual,Images,data,paths,load
from gallery import C
from pathlib import Path
import time,hashlib

N=224
DELTA=16
AXES=(2,3)
DIMS=(-2,-1)


def signs(device):
    ix=np.arange(N**2).reshape(N,N)
    pairs=np.minimum(ix,np.roll(ix[::-1,::-1],(1,1),(0,1)))
    _,labels=np.unique(pairs,return_inverse=True)
    rng=np.random.default_rng(42)
    z=rng.choice([-1.,1.],(2,int(labels.max()+1)))[:,labels.reshape(N,N)]
    assert np.array_equal(z,np.roll(z[:,::-1,::-1],(1,1),(1,2)))
    return t.tensor(z,device=device,dtype=t.float32)


def views(x,sign,verify=False):
    # C is the sum of its midpoint and an odd signal. Sign changes affect only the odd part.
    n=len(x)
    shifts=t.stack([t.roll(x,k,axis) for axis in AXES for k in (DELTA,-DELTA)],1)
    plus,minus=shifts[:,::2],shifts[:,1::2]
    mid=(plus+minus)*.5
    dif=(plus-minus)*.5
    spec=t.fft.rfft2(dif)
    dist=t.fft.irfft2(spec[:,None]*sign[None,:,None,None,:,:N//2+1],s=(N,N))
    distorted=t.stack([mid[:,None]+dist,mid[:,None]-dist],3).flatten(2,3)
    result=t.cat([shifts[:,None],distorted],1)
    stats=None
    if verify:
        outside=((result<0)|(result>255)).double().mean((2,3,4,5))
        e=(result-x[:,None,None]).double().square().mean((3,4,5)).sqrt()
        rms=(e-e[:,:1]).abs().amax((1,2))
        err=(distorted[:,:,::2]+distorted[:,:,1::2]-2*mid[:,None]).abs().flatten(1).amax(1)
        stats=t.cat([outside,rms[:,None],err[:,None],e[:,0].mean(1,keepdim=True)],1)
    return result,stats


def direct(x,sign):
    x=x.double()
    coeff=t.fft.fft2(x)
    phase=t.arange(N,device=x.device,dtype=t.double)*2*np.pi*DELTA/N
    expected=[]
    for s in (t.ones_like(sign[0]),*sign):
        for a in (phase[:,None],phase[None,:]):
            for k in (-1,1):
                z=t.fft.ifft2(coeff*t.exp(1j*k*s*a))
                assert float(z.imag.abs().max())<1e-7
                expected.append(z.real)
    return t.stack(expected,1).view(len(x),3,4,3,N,N)


def encode(v,rgb,sign,verify=False):
    x=rgb.permute(0,3,1,2).float().contiguous()
    imgs,stats=views(x,sign,verify)
    batch=imgs.flatten(0,2).permute(0,2,3,1)
    z=t.cat([visual(v,u)[2] for u in batch.split(256)]).view(len(x),3,4,512)
    return z.double().mean(2),stats


@t.inference_mode()
def run(j,v,sign):
    start=time.monotonic()
    split='sketchy_'+j
    files=paths(split)[1]
    src='p376_ce'+j+'.npz'
    sha=verified((src,'ce_language'))
    ref=np.load(src)['g']
    h=hashlib.sha256()
    values,stats=[],[]
    n=0
    for raw in data.threaded_batches(Images(files),48,10,True):
        h.update(raw.numpy())
        rgb=raw.cuda(non_blocking=True)
        z,m=encode(v,rgb,sign,True)
        if not n:
            x=rgb[:4].permute(0,3,1,2).float().contiguous()
            a=views(x,sign)[0]
            control=float((a-direct(x,sign)).abs().max())
            alone=float((z[:1]-encode(v,rgb[:1],sign)[0]).abs().max())
            orig=float((visual(v,rgb)[2].cpu()-t.tensor(ref[:len(raw)])).abs().max())
            print('check',j,control,alone,orig)
            assert control<.001 and max(alone,orig)<.0002
        values.append(z)
        stats.append(m)
        n+=len(rgb)
        if n%1920==0:print(j,n,round(time.monotonic()-start,1))
    assert h.hexdigest()==C['coverage'][split][2] and n==len(files)==len(ref)
    vals=t.cat(values).cpu().numpy()
    stats=t.cat(stats).cpu().numpy()
    assert np.isfinite(vals).all() and np.max(stats[:,3:5])<.001
    path=Path('shift'+j+'.npy')
    assert not path.exists()
    np.save(path,vals)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    print(j,digest,'[out c,d,d2, rms err,mid err,orig rms]',stats.mean(0),stats.max(0))
    save('coherent_encode',j,dict(n=n,views=12,workers=10,source=sha,rgb=h.hexdigest(),sha=digest,
         direct=control,single=alone,original=orig,mean=stats.mean(0).tolist(),peak=stats.max(0).tolist(),
         signs=hashlib.sha256(sign.cpu().numpy().tobytes()).hexdigest(),device=t.cuda.get_device_name(),
         seconds=time.monotonic()-start,memory=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    v=load()
    s=signs('cuda')
    for j in '12':run(j,v,s)
    print('DONE')
