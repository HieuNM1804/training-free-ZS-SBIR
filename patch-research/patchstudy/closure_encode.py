"""One sketch at a time. No target-gallery state, class name, or external model."""
from color_completion_encode import worker,DataLoader,checksum,cv2,load,paths,data,encode,Images
from fp_fill_check import det
from fill_location_encode import remap,permutation
from direct_core import init,save,t,np,verified
from pathlib import Path
import hashlib,time

KEYS=('test','closed','stroke','inside','random','scatter','block','flat')


class Interior(Images):
    def __getitem__(self,i):
        raw=super().__getitem__(i)
        gray=cv2.cvtColor(raw.numpy(),cv2.COLOR_RGB2GRAY)
        a=det(gray)
        d=cv2.distanceTransform((gray>=128).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        d2=np.rint(d.astype('float64')**2).clip(0,100352).astype('int32')
        return raw,t.from_numpy(a),t.from_numpy(d2)


def fields(raw,a,d2):
    f=raw.amin(-1)==255
    g=.5*a*f
    closed=.5*(g==.5).float()
    n=len(g)
    def blocks(x):
        return x.reshape(n,7,32,7,32).transpose(2,3).reshape(n,49,1024)
    def canvas(x):
        return x.reshape(n,7,7,32,32).transpose(2,3).reshape(n,224,224)
    z,m=blocks(g),blocks(f)
    ran=canvas(remap(z,m,permutation()))
    x,w=g.flatten(1),f.flatten(1)
    rev=remap(x,w).reshape_as(g)
    perm=t.tensor(np.random.default_rng(42).permutation(224*224),device=g.device)
    scatter=remap(x,w,perm).reshape_as(g)
    sort=x.sort(dim=1,descending=True).values
    near=d2.flatten(1).masked_fill(~w,100353).argsort(dim=1,stable=True)
    stroke=t.empty_like(x).scatter_(1,near,sort).reshape_as(g)
    def mean(x,f):
        return (x.double().sum(-1,keepdim=True)/f.sum(-1,keepdim=True).clamp_min(1)).float()*f
    block=canvas(mean(z,m))
    flat=mean(x,w).reshape_as(g)
    assert t.equal(blocks(ran).sort(2).values,z.sort(2).values)
    for y in [stroke,rev,scatter]:
        assert t.equal(y.flatten(1).sort(dim=1,descending=True).values,sort)
    assert (blocks(block).double().sum(-1)-z.double().sum(-1)).abs().max()<3.2e-5
    allg=t.stack([g,closed,stroke,rev,ran,scatter,block,flat],1)
    assert (allg.amin(1)>=0).all() and (allg.amax(1)<=.5).all() and not allg.amax(1)[~f].any()
    area=allg.double().mean((-1,-2))
    assert (area[:,2:]-area[:,:1]).abs().max()<1e-7
    return allg,area[:,:2]


def read(v,raw,a,d2):
    z,m=fields(raw,a,d2)
    x=raw.permute(0,3,1,2).contiguous().float()/255
    filled=(x[:,None]*(1-z[:,:,None])).flatten(0,1)
    mu,sd=[t.tensor(w,device=x.device)[:,None,None] for w in (data.CLIP_MEAN,data.CLIP_STD)]
    return encode(v,(filled-mu)/sd)[1].reshape(len(raw),len(KEYS),512),m


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    ref='fill_choice'+j+'.npz'
    sha=verified((ref,'fill_choice_encode'))
    Q=t.tensor(np.load(ref)['views'][:,1],device='cuda')
    files=paths('sketchy_'+j)[3]
    h=hashlib.sha256()
    stream=DataLoader(Interior(files),batch_size=48,num_workers=10,worker_init_fn=worker,pin_memory=True,
                      multiprocessing_context='fork',prefetch_factor=2)
    out=[]
    n=0
    for batch in stream:
        h.update(batch[0].numpy())
        args=[a.cuda(non_blocking=True) for a in batch]
        z,m=read(v,*args)
        if n==0:
            err=float((z[0]-read(v,*[x[:1] for x in args])[0][0]).abs().max())
            assert err<1e-4
        out.append((z,m))
        n+=len(z)
        if n%3072==0:print(j,n,round(time.monotonic()-start,1))
    z=t.cat([x for x,_ in out])
    m=t.cat([x for _,x in out])
    assert h.hexdigest() in Path('ce_tokens.log').read_text() and n==len(Q)
    replay=float((z[:,0]-Q).abs().max())
    assert replay<1e-4
    path='closure'+j+'.npz'
    assert not Path(path).exists()
    np.savez(path,q=z.cpu().numpy(),mass=m.cpu().numpy(),keys=KEYS)
    token=checksum(path)
    print(j,token)
    save('closure_encode',j,dict(sha=token,reference=sha,sketch=h.hexdigest(),keys=KEYS,
         replay=replay,alone=err,n=len(Q),seconds=time.monotonic()-start,workers=10,
         empty=int((m[:,0]==0).sum()),majority=int((m[:,0]>2*m[:,1]).sum()),
         device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    v=load()
    for j in '12':run(j,v)
    print('DONE')
