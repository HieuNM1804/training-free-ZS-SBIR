"""Monotone reparameterization of internal stroke gaps. No other input is consulted."""
from matched_encode import Interior,worker,DataLoader,cv2,load,paths,visual
from direct_core import init,save,verified,t,np
from pathlib import Path
import time,hashlib


def expand(black):
    # Process one axis. Pixel boundaries are 0,...,224. Internal white runs [l,r).
    i=t.arange(224,device=black.device)
    n=len(black)
    l=t.where(black,i+1,0).cummax(2).values
    r=t.where(black,i,224).flip(2).cummin(2).values.flip(2)
    gap=(l>0)&(r<224)&~black
    start=gap&(l==i)
    d=(r-l).double().clamp(min=1.)
    # P(two facing boundaries are separated by a random phase grid) = min(1,d/32).
    w=t.where(gap,(32./d).clamp(min=1),1.).mean(1)
    support=black.any(1)
    lo=t.where(support,i,224).amin(1,keepdim=True)
    hi=t.where(support,i+1,0).amax(1,keepdim=True)
    inside=(i>=lo)&(i<hi)
    length=(hi-lo).clamp(min=1)
    a=t.where(inside,w*(length/(inside*w).sum(1,keepdim=True).clamp(min=1)),1.)
    b=a.gather(1,t.where(inside,lo+hi-1-i,i))
    assert t.equal(a.sort(1).values,b.sort(1).values)
    assert (a>0).all()
    def warp(scale):
        forward=t.nn.functional.pad(scale.cumsum(1),(1,0))
        assert (forward[:,-1]-224.).abs().max()<1.e-9
        # Inverse CDF sampling at the original output pixel centers.
        v=(i.double()+.5).expand(n,-1).contiguous()
        idx=t.searchsorted(forward,v,right=True)-1
        x=idx+(v-forward.gather(1,idx))/scale.gather(1,idx)
        assert (x[:,1:]>x[:,:-1]).all()
        assert t.where(inside,0.,x-v).abs().max()<1.e-9
        z=forward[:,None].expand(-1,224,-1)
        width=z.gather(2,r)-z.gather(2,l)
        prob=(width/32.).clamp(min=0,max=1)
        return (x/112-1).float(),(prob*start).sum((1,2))
    xx,pa=warp(a)
    yy,pb=warp(b)
    nrun=start.sum((1,2))
    base=((d/32).clamp_max(1)*start).sum((1,2))
    stats=t.stack([nrun,base,pa,pb],1)
    return t.stack([xx,yy],1),stats


def inputs(x,a):
    black=x.sum(3)<384
    horiz,counts=expand(black)
    vert,other=expand(black.transpose(1,2))
    # Transform the exact same ink and paint fields together.
    gray=1-.5*a*(x.amin(-1)==255)
    original=t.cat([x.float(),x*gray[:,:,:,None]],3).permute(0,3,1,2).contiguous()
    result=[]
    for loc in (0,1):
        gx=horiz[:,loc,None,:].expand(-1,224,-1)
        gy=vert[:,loc,:,None].expand(-1,-1,224)
        z=255.-t.nn.functional.grid_sample(255.-original,t.stack([gx,gy],3),align_corners=False)
        raw,paint=z.permute(0,2,3,1).chunk(2,3)
        result.extend([raw,raw.flip(2),paint,paint.flip(2)])
    return t.cat(result),counts+other


def extract(v,x,a):
    batch,counts=inputs(x,a)
    fp,q=visual(v,batch)[:2]
    return t.stack([fp,q],1).view(2,4,len(x),2,512).permute(2,0,1,3,4).contiguous(),counts


def synthetic():
    x=t.full((3,224,224,3),255,dtype=t.uint8,device='cuda')
    x[1,1:11,10]=0
    x[1,1:11,12]=0
    x[1,1:11,15]=0
    x[1,1:11,87]=0
    x[2]=x[1].transpose(0,1)
    y,c=inputs(x,t.zeros_like(x[:,:,:,0]).float())
    assert (y[::3]==255).all()
    assert c[0].sum()==0 and t.equal(c[1],c[2])
    assert c[1,0]==30 and c[1,1]==10*(1+3/32) and c[1,2]>c[1,1]
    return c.tolist()


@t.inference_mode()
def run(j,v,examples):
    start=time.monotonic()
    files=paths('sketchy_'+j)[3]
    streams=DataLoader(Interior(files),batch_size=40,num_workers=10,worker_init_fn=worker,
                       pin_memory=True,multiprocessing_context='fork',prefetch_factor=2)
    h=hashlib.sha256()
    values=[]
    stats=[]
    n=0
    for raw,alpha,_ in streams:
        h.update(raw.numpy())
        x,a=raw.cuda(non_blocking=True),alpha.cuda(non_blocking=True)
        u,c=extract(v,x,a)
        if not n:
            solo,q=extract(v,x[:1],a[:1])
            single=float((u[:1]-solo).abs().max())
            delta=float((q-c[:1]).abs().max())
            print(j,'single & geometry',single,delta,flush=True)
            assert single<2.e-4 and delta<1.e-9
        values.append(u)
        stats.append(c)
        n+=len(x)
        if n%2400==0:print(j,n,round(time.monotonic()-start,1),flush=True)
    assert h.hexdigest() in Path('ce_tokens.log').read_text() and n==len(files)
    u=t.cat(values).cpu().numpy()
    count=t.cat(stats).cpu().numpy()
    assert np.isfinite(u).all() and u.shape==(n,2,4,2,512)
    dst=Path('stroke_spacing'+j+'.npz')
    assert not dst.exists()
    np.savez(dst,u=u,count=count)
    with dst.open('rb') as handle:ident=hashlib.file_digest(handle,'sha256').hexdigest()
    odds=count.sum(0)[1:]/count[:,0].sum()
    print(j,odds,ident,flush=True)
    save('stroke_spacing_encode',j,dict(n=n,sha=ident,sketch=h.hexdigest(),synthetic=examples,
         single=single,geometry_abs=delta,views=['raw','flip','gray','gray_flip'],heads=['fp','p376'],
         odds=odds.tolist(),gaps=int(count[:,0].sum()),workers=10,seconds=time.monotonic()-start,
         device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated()))


if __name__=='__main__':
    init()
    cv2.setNumThreads(1)
    examples=synthetic()
    print('synthetic',examples,flush=True)
    v=load()
    for j in '12':run(j,v,examples)
    print('DONE')
