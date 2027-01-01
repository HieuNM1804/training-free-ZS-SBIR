"""Compare adapting patch starts and zooming the same ink area within each input."""
from direct_core import features,labels,post,evaluate,independent,interval,init,save,t,np
from arrange_encode import read,data,load,paths,Images
from second_order import compare
from pathlib import Path
import hashlib,time
import torch.nn.functional as fn


def frame(x):
    # x on [0,1] NCHW. Coordinates are in pixels, y then x.
    ink=x.mean(1)<128/255
    valid=t.stack((ink.any(2),ink.any(1)),1)
    axis=t.arange(224,device=x.device)
    lo=t.where(valid,axis,224).amin(-1)
    hi=t.where(valid,axis+1,0).amax(-1)
    blank=~valid.any((1,2))
    lo=t.where(blank[:,None],0,lo)
    hi=t.where(blank[:,None],224,hi)
    w=(hi-lo).amax(-1,keepdim=True).clamp(min=32)
    start=(lo+hi-w)//2
    return start,w,blank


def sample(x,coord):
    # integer coordinates, white outside the original canvas
    b=t.arange(len(x),device=x.device)[:,None,None]
    y=coord[:,0,:,None]
    z=coord[:,1,None,:]
    inp=x.permute(0,2,3,1)
    return t.where(((y>=0)&(y<224)&(z>=0)&(z<224))[...,None],
                   inp[b,y.clamp(0,223),z.clamp(0,223)],1.).permute(0,3,1,2).contiguous()


def windows(x):
    start,w,empty=frame(x)
    a=t.arange(224,device=x.device)
    center=sample(x,(start+(w-224)//2)[:,:,None]+a)
    off=((w-32)*t.arange(7,device=x.device)+3)//6
    steps=start[:,:,None]+off[:,None,:]
    coord=steps.repeat_interleave(32,2)+a%32
    stride=sample(x,coord)
    # grid_sample on (1-x) makes zero padding white.
    p=t.minimum((w*((a+.5)/224)).clamp_min(.5),w-.5)
    grid=(start[:,:,None]+p[:,None,:])/112-1
    yy=grid[:,0,:,None].expand(-1,224,224)
    xx=grid[:,1,None,:].expand(-1,224,224)
    zoom=1-fn.grid_sample(1-x,t.stack([xx,yy],-1),align_corners=False)
    batch=t.cat([x,center,zoom,stride])
    cells=fn.max_pool2d((batch.mean(1,keepdim=True)<128/255).float(),32,32).bool()[:,0]
    active=t.stack(cells.sum((1,2)).chunk(4),1)
    unique=t.cat([t.ones_like(off[:,:1],dtype=t.bool),off[:,1:]!=off[:,:-1]],1)
    count=(cells[-len(x):]&unique[:,:,None]&unique[:,None,:]).sum((1,2))
    stats=t.cat([w,active,count[:,None],empty[:,None]],1)
    return batch[len(x):],stats


def encode(v,files,Q):
    t0=time.monotonic()
    mu,sd=[t.tensor(z,device='cuda')[:,None,None] for z in (data.CLIP_MEAN,data.CLIP_STD)]
    def readout(x):
        z=v.conv1((x-mu)/sd).flatten(2).transpose(1,2)
        return read(v,z+v.positional_embedding[1:])
    out=[]
    stats=[]
    for raw in data.threaded_batches(Images(files),96,10,True):
        x=raw.cuda(non_blocking=True).permute(0,3,1,2).float().contiguous()/255
        crop,m=windows(x)
        q=t.stack(readout(crop).chunk(3),1)
        if not out:
            z=x[:1]
            one,ms=windows(z)
            assert t.equal(ms,m[:1])
            err=float((readout(one)-q[0]).abs().max())
            ref=float((readout(x)-Q[:len(x)]).abs().max())
            # Independent integer indexing check including first and last windows.
            start,w,_=frame(x)
            check=fn.pad(x,(224,)*4,value=1.)
            for k in (0,3,6):
                u0,u1=(224+start[0]+((w[0]-32)*k+3)//6).tolist()
                assert t.equal(check[0,:,u0:u0+32,u1:u1+32],one[2,:,k*32:k*32+32,k*32:k*32+32])
            print('replay',err,ref)
            assert max(err,ref)<1e-4
        out.append(q)
        stats.append(m)
        if len(out)%64==0:print(len(out)*96,time.monotonic()-t0)
    return t.cat(out),t.cat(stats),dict(replay=err,ref=ref,seconds=time.monotonic()-t0)


def breakdown(a,y,m,mask):
    r=compare({k:v[mask] for k,v in a.items()},y[mask],'stride')
    r.update(n=int(mask.sum()),n_class=int(len(np.unique(y[mask]))),
             counts=m[mask].mean(0).tolist(),blank=int(m[mask,-1].sum()))
    r['zoom_change']=[interval((a['zoom']-a[k])[mask,0],y[mask]) for k in ('orig','center')]
    return r


@t.inference_mode()
def run(v,j):
    F,H,Q,B,T,V,hashes=features(j)
    x,m,stats=encode(v,paths('sketchy_'+j)[3],Q)
    path=Path('ink_coverage'+j+'.npz')
    assert not path.exists()
    m=m.cpu().numpy()
    np.savez(path,x=x.cpu().numpy(),m=m)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    print(j,digest)
    names,L,Y,pi=labels(j)
    U=T.double()
    P=post(B.double(),U)
    checks=independent(lambda q,b:post(q.double(),U)@post(b.double(),U).T,x[:,2],B)
    assert max(checks['max_abs'])<1e-10
    rows={}
    for i in range(0,len(Y),512):
        sl=slice(i,i+512)
        for k,f in zip(('orig','center','zoom','stride'),(Q[sl],*x[sl].unbind(1))):
            s=post(f.double(),U)@P.T
            rows.setdefault(k,[]).append(evaluate(s[:,pi],L,Y[sl],j).cpu())
    a={k:t.cat(l).double().numpy() for k,l in rows.items()}
    y=Y.cpu().numpy()
    o=breakdown(a,y,m,m[:,0]>0)
    for k,p in [('small',m[:,0]<=160),('large',m[:,0]>160)]:
        if p.any():o[k]=breakdown(a,y,m,p)
    o.update(inputs=hashes,cache=digest,independent=checks,device=t.cuda.get_device_name(),
             peak=t.cuda.max_memory_allocated(),workers=10,**stats)
    for b in (o,o.get('small',{}),o.get('large',{})):
        if b:print(j,b['n'],{k:round(x[0],3) for k,x in b['metrics'].items()},b['counts'])
    save('ink_coverage',j,o)


if __name__=='__main__':
    init()
    model=load()
    for j in '12':run(model,j)
    print('DONE')
