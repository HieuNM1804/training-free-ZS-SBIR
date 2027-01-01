"""Image-only transformation of one query with exactly matched grayscale budgets."""
from pathlib import Path
import hashlib
import cv2
import torch as t
import numpy as np
from skimage.morphology import reconstruction
from allpatch import AllPatches,Images,load,paths,query_stream
from selcore import init,save
from cr_propose import file_hash


def escape(gray):
    space=gray>=128
    d=cv2.distanceTransform(space.astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    if space.all():return np.zeros_like(d),np.zeros_like(d),d
    edge=d.copy()
    edge[1:-1,1:-1]=0.
    b=reconstruction(edge,d,method='dilation',footprint=np.ones((3,3),np.uint8))
    assert (b>=0).all() and (b<=d+1.e-6).all()
    return np.where(space,1-b/np.maximum(d,1),0),space&(b==0),d


def verify():
    g=np.full((17,17),255,np.uint8)
    cv2.rectangle(g,(3,3),(13,13),0,1)
    a,s,d=escape(g)
    assert a[8,8]==1 and s[8,8] and a[0,0]==0
    g[3,8]=255
    a,s,d=escape(g)
    assert 0<a[8,8]<1 and not s[8,8]
    # Reachability at every distinct positive level for challenging small images.
    checks=0
    for g in [g,*[np.where(np.random.default_rng(i).random((17,17))<.27,0,255).astype('uint8') for i in range(8)]]:
        a,s,d=escape(g)
        b=np.zeros_like(d)
        for level in np.unique(d[d>0]):
            _,lab=cv2.connectedComponents((d>=level).astype('uint8'),connectivity=8)
            roots=np.unique(np.r_[lab[:,0],lab[:,-1],lab[0],lab[-1]])
            b[np.isin(lab,roots[roots>0])]=level
            checks+=1
        assert np.allclose((1-a)*d,b,atol=1e-5)
    return checks


# Fixed order given image coordinates, independent of query identity and replay batch.
yy,xx=np.indices((224,224))
rings=np.floor(np.hypot(yy-111.5,xx-111.5)).astype('int32').ravel()
random_order=np.random.default_rng(42).permutation(224*224)
radial=random_order[np.argsort(rings[random_order],kind='stable')]
identity=np.argsort(rings,kind='stable')


class Render(Images):
    def __getitem__(self,i):
        raw=super().__getitem__(i).numpy()
        g=cv2.cvtColor(raw,cv2.COLOR_RGB2GRAY)
        a,closed,d=escape(g)
        def budget(x):
            return np.rint(.5*g*x).astype('uint8').ravel()
        base=budget(a)
        hard=budget(closed)
        # Shuffle only within a radius bin on unmodified white pixels.
        free=(raw==255).all(-1).ravel()
        perm=base.copy()
        perm[radial[free[radial]]]=base[identity[free[identity]]]
        # Place that same multiset as close as possible to existing ink.
        prox=base.copy()
        vals=base[free]
        idx=np.flatnonzero(free)
        order=idx[np.argsort(d.ravel()[idx],kind='stable')]
        prox[order]=np.sort(vals)[::-1]
        assert base.sum()==perm.sum()==prox.sum()
        loss=np.stack((base,hard,perm,prox)).reshape(4,224,224,1)
        shaped=(raw.astype(np.int16)[None]-loss).clip(0,255).astype('uint8')
        amt=raw.sum().astype(float)-shaped.sum((1,2,3)).astype(float)
        assert amt[0]==amt[2]==amt[3]
        x=a.reshape(7,32,7,32).mean((1,3)).ravel()
        return t.from_numpy(shaped),t.from_numpy(x),t.from_numpy(raw)


class Encoder(AllPatches):
    def one(self,x):
        if x.shape!=(4,224,224,3) or x.dtype!=t.uint8:raise ValueError('four views of a single sketch')
        return self.fp(self.stem(x))


@t.inference_mode()
def run(m,j):
    files=paths('sketchy_'+j)[3]
    stream=t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    rgb=t.zeros((4,224,224,3),device='cuda',dtype=t.uint8)
    with t.cuda.stream(stream):
        for _ in range(4):m.one(rgb)
    t.cuda.current_stream().wait_stream(stream)
    graph=t.cuda.CUDAGraph()
    with t.cuda.graph(graph):vec=m.one(rgb)
    codes=[]
    vals=[]
    h=hashlib.sha256()
    n=0
    # CPU-side curve processing overlaps graph replay and includes no model work.
    batches=t.utils.data.DataLoader(Render(files),batch_size=24,num_workers=10,pin_memory=True,
          shuffle=False,worker_init_fn=worker,prefetch_factor=2,multiprocessing_context='fork')
    check=0.
    for views,x,raw in batches:
        h.update(memoryview(raw.numpy()).cast('B'))
        buf=[]
        for item in views.cuda(non_blocking=True):
            rgb.copy_(item)
            graph.replay()
            buf.append(vec.clone())
        z=t.stack(buf)
        if n==0:
            ref=t.cat([m.fp(m.stem(w.cuda()[None])) for w in views[0]])
            check=float((ref-z[0]).abs().max())
            assert check<1e-4
        codes.append(z.cpu())
        vals.append(x)
        n+=len(views)
        if n%1536==0:print(j,n,len(files))
    assert h.hexdigest() in Path('ce_tokens.log').read_text() and n==len(files)
    dest=Path('enclose'+j+'.npz')
    assert not dest.exists()
    np.savez(dest,v=t.cat(codes).numpy(),w=t.cat(vals).numpy())
    save('enclosure',j,dict(device=t.cuda.get_device_name(),n=n,rgb=h.hexdigest(),sha=file_hash(dest),
        views=['soft','closed','rings','near_ink'],check=check,tests=verify(),workers=10))


def worker(i):
    cv2.setNumThreads(1)
    t.set_num_threads(1)


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    print('reachability tests',verify())
    with t.inference_mode():
        model=Encoder(load())
        for j in '12':run(model,j)
    print('DONE')
