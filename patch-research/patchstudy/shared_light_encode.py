"""Resolve per-region heights once per drawing. Use matched four-light sets at every pixel."""
from open_encode import Interior,worker,DataLoader,checksum,cv2,load,paths,data,encode,Path
from direct_core import init,save,t,np,verified
from fp_fill_check import det
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from threadpoolctl import threadpool_limits
import time,hashlib


def solve(m):
    # Five-point Laplacian with Dirichlet zero outside the ink-bounded support.
    h=np.zeros(m.shape,np.float64)
    idx=np.full(m.shape,-1,np.int32)
    n=int(m.sum())
    if not n:return h,0.
    u=np.arange(n,dtype=np.int32)
    idx[m]=u
    a,b=idx[:-1,:],idx[1:,:]
    c,d=idx[:,:-1],idx[:,1:]
    v=(a>=0)&(b>=0)
    w=(c>=0)&(d>=0)
    left=np.r_[a[v],c[w]]
    right=np.r_[b[v],d[w]]
    diag=np.full(n,4.)
    off=-np.ones(len(left))
    mat=coo_matrix((np.r_[diag,off,off],(np.r_[u,left,right],np.r_[u,right,left])),shape=(n,n)).tocsc()
    f=spsolve(mat,diag)
    assert f.min()>0
    err=np.max(np.abs(mat@f-diag))
    assert err<1.e-6
    h[m]=np.sqrt(f)
    return h,err


class Surface(Interior):
    def __getitem__(self,i):
        from gallery import Images
        raw=Images.__getitem__(self,i)
        gray=cv2.cvtColor(raw.numpy(),cv2.COLOR_RGB2GRAY)
        a=det(gray)*(raw.numpy().min(2)==255)
        m=a>0
        h,err=solve(m)
        x=np.pad(h,1,mode='constant')
        nx=(x[1:-1,:-2]-x[1:-1,2:])*.5
        ny=(x[:-2,1:-1]-x[2:,1:-1])*.5
        scale=1/np.sqrt(1+nx*nx+ny*ny)
        normal=np.stack([nx*scale,ny*scale]).astype(np.float32)
        labels,n=ndi.label(m)
        count=np.bincount(labels.ravel(),minlength=n+1)
        mode=np.argmax(count[1:])+1 if n else 0
        rng=np.random.default_rng(42)
        key=rng.integers(0,4,n+1,dtype=np.int32)
        k=key[labels]
        shifted=((k!=key[mode])&m).sum()
        info=np.array([m.sum(),n,shifted,err,count[mode] if n else 0],dtype=np.float64)
        return raw,t.from_numpy(a),t.from_numpy(normal),t.from_numpy(k),t.from_numpy(info)


def render(raw,a,normal,key):
    n=len(raw)
    lamp=t.cat([normal,-normal],1)
    perm=t.tensor(np.random.default_rng(42).integers(0,4,(224,224),dtype=np.int32),device=raw.device)
    def rotated(offset):
        return lamp.gather(1,((t.arange(4,device=raw.device)[None,:,None,None]+offset[:,None])%4))
    field=t.stack([lamp,rotated(key),rotated(perm[None].expand(n,-1,-1))],1)
    weights=1-a[:,None,None]*(1-field)*.5
    gray=1-a*.5
    err=(weights.double().mean(2)-gray[:,None]).abs().max()
    assert err<2.e-7 and weights.min()>=0 and weights.max()<=1
    check=weights.sort(2).values
    assert t.equal(check[:,0],check[:,1]) and t.equal(check[:,0],check[:,2])
    x=raw.permute(0,3,1,2).contiguous().float()/255
    flat=x*gray[:,None]
    rasters=weights.flatten(1,2)[:,:,None]*x[:,None]
    return t.cat([rasters,flat[:,None],flat.flip(3)[:,None]],1),err


def extract(v,raw,a,normal,key,all_views):
    imgs,err=render(raw,a,normal,key)
    mu,sd=[t.tensor(w,device=raw.device)[:,None,None] for w in (data.CLIP_MEAN,data.CLIP_STD)]
    if not all_views:imgs=imgs[:,:4]
    vals=t.cat([encode(v,(chunk-mu)/sd)[1] for chunk in imgs.flatten(0,1).split(256)])
    return vals.view(len(raw),-1,512),err


@t.inference_mode()
def run(j,v):
    start=time.monotonic()
    src='open'+j+'.npz'
    sha=verified((src,'open_encode'))
    with np.load(src) as z:
        ref=t.tensor(z['q'][:,0],device='cuda')
        mass=z['mass'][:,0]
    files=paths('sketchy_'+j)[3]
    h=hashlib.sha256()
    ds=Surface(files)
    batch=DataLoader(ds,batch_size=40,num_workers=10,worker_init_fn=worker,pin_memory=True,
                     multiprocessing_context='fork',prefetch_factor=2)
    out=[]
    stats=[]
    n=0
    err=0.
    for z in batch:
        h.update(z[0].numpy())
        args=[x.cuda(non_blocking=True) for x in z[:4]]
        values,e=extract(v,*args,True)
        err=max(err,float(e))
        if not n:
            alone=extract(v,*[x[:1] for x in args],False)[0]
            re=float((values[:1,:4]-alone).abs().max())
            print(j,'first',re,'sizes',z[4][:3].tolist())
            assert re<1.e-4
        stats.append(z[4])
        out.append(values)
        n+=len(values)
        if n%1600==0:print(j,n,round(time.monotonic()-start,1))
    x=t.cat(out)
    info=t.cat(stats).numpy()
    assert h.hexdigest() in Path('ce_tokens.log').read_text() and len(ref)==n==len(files)
    replay=float((x[:,12]-ref).abs().max())
    assert replay<1e-4 and np.array_equal(mass==0,info[:,0]==0),(replay,(mass==0).sum())
    assert t.isfinite(x).all()
    file=Path('light'+j+'.npz')
    assert not file.exists()
    np.savez(file,q=x.cpu().numpy(),info=info)
    digest=checksum(file)
    print(j,digest,info.mean(0),err,replay)
    save('shared_light_encode',j,dict(sha=digest,reference=sha,sketch=h.hexdigest(),n=n,views=14,workers=10,
            sizes=info.mean(0).tolist(),residual=float(info[:,3].max()),midpoint=err,alone=re,replay=replay,
            seconds=time.monotonic()-start,peak=t.cuda.max_memory_allocated(),device=t.cuda.get_device_name()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    v=load()
    with threadpool_limits(limits=1):
        for j in '12':run(j,v)
    print('DONE')
