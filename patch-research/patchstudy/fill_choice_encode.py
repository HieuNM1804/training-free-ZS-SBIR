"""Create the independent FP and Q responses to one fixed white-area intervention."""
from color_completion_encode import Inside,worker,DataLoader,checksum,cv2,load,paths,data,encode,Images
from direct_core import t,np,save,init,verified
from pathlib import Path
import hashlib,time


def visual(v,raw):
    x=raw.permute(0,3,1,2).contiguous().float()/255
    mu,sd=[t.tensor(w,device=x.device)[:,None,None] for w in (data.CLIP_MEAN,data.CLIP_STD)]
    return encode(v,(x-mu)/sd)


def altered(v,raw,a):
    mask=.5*a*(raw.amin(-1)==255)
    return visual(v,raw.float()*(1-mask[:,:,:,None]))[:2]


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    ref='fill_mean'+j+'.npz'
    sha=verified((ref,'fill_mean_encode'))
    Q=t.tensor(np.load(ref)['q'][:,3],device='cuda')
    files=paths('sketchy_'+j)[3]
    h=hashlib.sha256()
    stream=DataLoader(Inside(files),batch_size=128,num_workers=10,worker_init_fn=worker,pin_memory=True,
                      multiprocessing_context='fork',prefetch_factor=2)
    out=[]
    n=0
    for raw,a in stream:
        h.update(raw.numpy())
        x=raw.cuda(non_blocking=True)
        a=a.cuda(non_blocking=True)
        f,z=altered(v,x,a)
        if n==0:
            alone=altered(v,x[:1],a[:1])
            err=max(float((c[:1]-d).abs().max()) for c,d in zip((f,z),alone))
            assert err<1e-4
        same=(.5*a*(x.amin(-1)==255)).sum((1,2))==0
        out.append((t.stack([f,z],1),same))
        n+=len(raw)
        if n%4096==0:print(j,n,round(time.monotonic()-start,1))
    z=t.cat([x for x,_ in out])
    same=t.cat([x for _,x in out])
    assert h.hexdigest() in Path('ce_tokens.log').read_text() and n==len(Q)
    replay=float((z[:,1]-Q).abs().max())
    assert replay<1e-4
    path='fill_choice'+j+'.npz'
    assert not Path(path).exists()
    np.savez(path,views=z.cpu().numpy(),same=same.cpu().numpy())
    token=checksum(path)
    print(j,token)
    save('fill_choice_encode',j,dict(sha=token,reference=sha,sketch=h.hexdigest(),
         replay=replay,alone=err,n=len(Q),seconds=time.monotonic()-start,workers=10,
         same=int(same.sum()),device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    v=load()
    for j in '12':run(j,v)
    print('DONE')
