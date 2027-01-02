"""D4 acting on intra-patch coordinates, patch addresses, or both. Exact pixel checks."""
from arrange_encode import read,data,load,paths,Images
from direct_core import t,np,save,init,verified
from pathlib import Path
import time,hashlib

KINDS=('inside','address','joint')


def group(x,g,dims):
    if g>=4:x=x.flip(dims[1])
    return t.rot90(x,g%4,dims)


def transform(raw,g,kind):
    z=raw.reshape(len(raw),7,32,7,32,3)
    if kind!='address':z=group(z,g,(2,4))
    if kind!='inside':z=group(z,g,(1,3))
    return z.reshape_as(raw)


def connections(raw):
    a=raw[...,0]<128
    return ((a[:,31:-1:32,:]&a[:,32::32,:]).sum((1,2))+
            (a[:,:,31:-1:32]&a[:,:,32::32]).sum((1,2)))


def extract(v,raw,check=False):
    n=len(raw)
    x=t.stack([transform(raw,g,'inside') for g in range(8)],1)
    assert t.equal(x[:,0],raw)
    assert t.equal(x.reshape(n,8,7,32,7,32,3).sum((3,5)),raw.reshape(n,1,7,32,7,32,3).sum((3,5)).expand(n,8,7,7,3))
    assert (x[...,0]==x[...,1]).all() and (x[...,0]==x[...,2]).all()
    edge=connections(x.flatten(0,1)).view(n,8)
    mu,sd=[t.tensor(z,device=raw.device)[:,None,None] for z in (data.CLIP_MEAN,data.CLIP_STD)]
    def stem(a):
        rgb=(a.permute(0,3,1,2).contiguous().float()/255-mu)/sd
        return v.conv1(rgb).flatten(2).transpose(1,2)
    z=stem(x.flatten(0,1)).reshape(n,8,49,768)
    grid=t.arange(49,device=raw.device).reshape(7,7)
    lut=t.stack([group(grid,g,(0,1)).flatten() for g in range(8)])
    assert t.unique(lut,dim=0).shape==(8,49)
    a=z[:,0][:,lut]
    b=z.gather(2,lut[None,:,:,None].expand(n,-1,-1,768))
    layouts=[z,a,b]
    err=0.
    if check:
        for g in range(8):
            joint=transform(raw[:4],g,'joint')
            assert t.equal(joint,group(raw[:4],g,(1,2)))
            assert t.equal(connections(joint),connections(raw[:4]))
            for k,batch in zip(KINDS,layouts):
                rgb=transform(raw[:4],g,k)
                err=max(err,float((stem(rgb)-batch[:4,g]).abs().max()))
        assert err<1.e-4,err
    allrows=t.cat([z,a[:,1:],b[:,1:]],1).flatten(0,1)
    result=t.cat([read(v,chunk+v.positional_embedding[1:]) for chunk in allrows.split(384)]).reshape(n,22,512)
    return result,edge,err


def unpack(z):
    return (z[:,:8],t.cat([z[:,:1],z[:,8:15]],1),t.cat([z[:,:1],z[:,15:22]],1))


@t.inference_mode()
def run(v,j):
    files=paths('sketchy_'+j)[3]
    start=time.monotonic()
    a,b='p376_ce'+j+'.npz','mirror'+j+'.npy'
    refs={file:verified((file,tag)) for file,tag in [(a,'ce_language'),(b,'mirror_encode')]}
    Q=t.tensor(np.load(a)['q'],device='cuda')
    flip=t.tensor(np.load(b)[:,1],device='cuda')
    parts=[]
    counts=[]
    n=0
    h=hashlib.sha256()
    for raw in data.threaded_batches(Images(files),32,10,True):
        h.update(raw.numpy())
        x=raw.cuda(non_blocking=True)
        u,edges,e=extract(v,x,n==0)
        if not n:
            err=e
            first=extract(v,x[:1])[0]
            single=float((u[:1]-first).abs().max())
            assert single<1e-4
        parts.append(u)
        counts.append(edges)
        n+=len(raw)
        if n%2048==0:print(j,n,round(time.monotonic()-start,2))
    out=t.cat(parts)
    c=t.cat(counts)
    ori,_,world=unpack(out)
    delta=[float((ori[:,0]-Q).abs().max()),float((world[:,4]-flip).abs().max())]
    assert max(delta)<1e-4 and h.hexdigest() in Path('ce_tokens.log').read_text() and n==len(files)
    path=Path('tile_views'+j+'.npy')
    assert not path.exists()
    np.save(path,out.cpu().numpy())
    with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    print(j,sha,delta,c.double().mean(0).tolist())
    save('tile_encode',j,dict(sha=sha,rgb=h.hexdigest(),inputs=refs,device=t.cuda.get_device_name(),
        delta=delta,alone=single,conv=err,n=n,workers=10,seconds=time.monotonic()-start,
        peak=t.cuda.max_memory_allocated(),connections=c.double().mean(0).tolist(),
        broken_rate=float((c[:,0,None]>c[:,1:]).double().mean())))


if __name__=='__main__':
    init()
    v=load()
    for j in '12':run(v,j)
    print('DONE')
