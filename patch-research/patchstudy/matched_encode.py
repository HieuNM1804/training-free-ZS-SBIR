"""Capture both heads in exactly the same forward passes for all four inputs."""
from open_encode import Interior,worker,DataLoader,cv2,load,paths
from fill_choice_encode import visual
from direct_core import t,np,init,save,verified
import time,hashlib
from pathlib import Path


def variants(v,raw,a):
    gray=1-.5*a*(raw.amin(-1)==255)
    painted=raw*gray[:,:,:,None]
    batch=t.cat([raw,raw.flip(2),painted,painted.flip(2)],0)
    f,q=visual(v,batch)[:2]
    return t.stack([f,q],1).reshape(4,len(raw),2,512).transpose(0,1).contiguous()


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    files=paths('sketchy_'+j)[3]
    streams=DataLoader(Interior(files),batch_size=72,num_workers=10,worker_init_fn=worker,
                       pin_memory=True,multiprocessing_context='fork',prefetch_factor=2)
    h=hashlib.sha256()
    values=[]
    n=0
    for raw,a,_ in streams:
        h.update(raw.numpy())
        x,y=raw.cuda(non_blocking=True),a.cuda(non_blocking=True)
        g=variants(v,x,y)
        if not n:
            single=float((g[:1]-variants(v,x[:1],y[:1])).abs().max())
            assert single<2.e-4
        values.append(g)
        n+=len(g)
        if n%3600==0:print(j,n,round(time.monotonic()-start,2))
    assert h.hexdigest() in Path('ce_tokens.log').read_text() and n==len(files)
    u=t.cat(values).cpu().numpy()
    assert np.isfinite(u).all() and u.shape==(n,4,2,512)
    sha={}
    errors={}
    for name,ext,log in [('ce_tokens','.npy','ce_tokens'),('p376_ce','.npz','ce_language'),
                         ('mirror','.npy','mirror_encode'),('light','.npz','shared_light_encode')]:
        p=name+j+ext
        sha[p]=verified((p,log))
        if name=='ce_tokens':diff=abs(u[:,0,0]-np.load(p,mmap_mode='r')[:,0])
        if name=='p376_ce':diff=abs(u[:,0,1]-np.load(p)['q'])
        if name=='mirror':diff=abs(u[:,1]-np.load(p))
        if name=='light':diff=abs(u[:,2:,1]-np.load(p)['q'][:,12:])
        errors[name]=float(diff.max())
    assert max(errors.values())<2.e-4,errors
    dst=Path('matched'+j+'.npy')
    assert not dst.exists()
    np.save(dst,u)
    with dst.open('rb') as handle:ident=hashlib.file_digest(handle,'sha256').hexdigest()
    print(j,errors,ident)
    save('matched_encode',j,dict(n=n,sha=ident,sketch=h.hexdigest(),old=sha,errors=errors,
         single=single,views=['raw','flip','gray','gray_flip'],heads=['fp','p376'],
         workers=10,seconds=time.monotonic()-start,device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    v=load()
    for j in '12':run(j,v)
    print('DONE')
