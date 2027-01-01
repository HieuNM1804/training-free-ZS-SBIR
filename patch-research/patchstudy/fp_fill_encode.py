"""Apply the exact same two grayscale fields before the FP and Q readouts."""
from negative_space_encode import odd,relocate,permutation,cv2,load,paths,data,encode
from fp_fill_check import Canonical as Space
from color_completion_encode import worker,DataLoader,checksum
from direct_core import t,np,save,init,verified
from pathlib import Path
import time,hashlib


def extract(v,raw,a,ink):
    g=.5*a*(raw.amin(-1)==255)
    r=odd(ink)
    main=g*r
    _,perm=relocate(main,r,g>0,permutation())
    fields=t.stack([t.zeros_like(g),main,perm],1)
    x=raw.permute(0,3,1,2).contiguous().float()/255
    filled=(x[:,None]*(1-fields[:,:,None])).flatten(0,1)
    mu,sd=[t.tensor(w,device=x.device)[:,None,None] for w in (data.CLIP_MEAN,data.CLIP_STD)]
    f,q=encode(v,(filled-mu)/sd)[:2]
    return t.stack([f,q],1).reshape(len(raw),3,2,512)


@t.inference_mode()
def run(j,v,repeat=False):
    start=time.monotonic()
    files=paths('sketchy_'+j)[3]
    hashes={}
    for k,log in [('negative_space'+j+'.npz','negative_space_encode'),
                  ('ce_tokens'+j+'.npy','ce_tokens'),('p376_ce'+j+'.npz','ce_language')]:
        hashes[k]=verified((k,log))
    f=t.tensor(np.load('ce_tokens'+j+'.npy',mmap_mode='r')[:,0],device='cuda')
    q=t.tensor(np.load('p376_ce'+j+'.npz')['q'],device='cuda')
    old=t.tensor(np.load('negative_space'+j+'.npz')['q'][:,[0,3]],device='cuda')
    h=hashlib.sha256()
    stream=DataLoader(Space(files),batch_size=64 if repeat else 96,num_workers=10,worker_init_fn=worker,pin_memory=True,
                      multiprocessing_context='fork',prefetch_factor=2)
    out=[]
    n=0
    hg=hashlib.sha256()
    for raw,a,ink in stream:
        h.update(raw.numpy())
        hg.update(a.numpy())
        args=[x.cuda(non_blocking=True) for x in (raw,a,ink)]
        z=extract(v,*args)
        if n==0:
            err=float((z[0]-extract(v,*[x[:1] for x in args])[0]).abs().max())
            assert err<1e-4
        out.append(z)
        n+=len(raw)
        if n%3072==0:print(j,n,round(time.monotonic()-start,1))
    z=t.cat(out)
    assert h.hexdigest() in Path('ce_tokens.log').read_text() and n==len(q)
    replay=[float((x-y).abs().max()) for x,y in ((z[:,0,0],f),(z[:,0,1],q),(z[:,1,1],old[:,0]))]
    shuffled=(z[:,2,1]-old[:,1]).abs().amax(1)
    print('replay',replay,'legacy shuffle',float(shuffled.max()),int((shuffled>1e-4).sum()))
    assert max(replay)<1e-4
    if not repeat:return z,hg.hexdigest()
    first,mask_sha=repeat
    assert hg.hexdigest()==mask_sha
    diff=(z-first).abs().amax((0,3))
    assert diff.max()<1e-4
    path='fp_fill'+j+'.npy'
    assert not Path(path).exists()
    np.save(path,first.cpu().numpy())
    token=checksum(path)
    print(j,token,replay)
    save('fp_fill_encode',j,dict(sha=token,inputs=hashes,sketch=h.hexdigest(),replay=replay,
         alone=err,n=len(q),second_seconds=time.monotonic()-start,workers=10,
         mask_sha=mask_sha,repeat=diff.tolist(),old_shuffle=float(shuffled.max()),
         old_shuffle_mismatch=int((shuffled>1e-4).sum()),
         device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    v=load()
    for j in '12':run(j,v,run(j,v))
    print('DONE')
