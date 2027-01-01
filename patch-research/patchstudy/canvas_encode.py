"""Factor preserved patch content, patch positions and new blank tokens."""
from arrange_encode import read,data,load,paths,Images
from direct_core import init,t,np,save,verified
from pathlib import Path
import torch.nn.functional as fn
import hashlib,time


def grids(v,x,check=False):
    z=v.conv1(x).flatten(2).transpose(1,2)
    pos=v.positional_embedding[1:]
    p=fn.interpolate(pos.T.reshape(1,768,7,7),(8,8),mode='bicubic',align_corners=False)
    p=p.flatten(2).transpose(1,2)[0]
    mu,sd=[t.tensor(a,device=x.device) for a in (data.CLIP_MEAN,data.CLIP_STD)]
    white=(1-mu)/sd
    blank=v.conv1(white[None,:,None,None].expand(1,-1,32,32)).flatten(1)
    ix=t.arange(64,device=x.device).view(8,8)
    corners=[ix[i:i+7,j:j+7].flatten() for i,j in [(0,0),(1,0),(0,1),(1,1)]]
    c=corners[0]
    rim=ix[~t.isin(ix,c)]
    codes=[z+pos,z+p[c],z+p[t.stack(corners)].mean(0)]
    branch=[t.cat([z+pos,(blank+p[rim])[None].expand(len(x),-1,-1)],1)]
    for d in corners:
        a=(blank+p)[None].expand(len(x),-1,-1).clone()
        a[:,d]=z+p[d]
        branch.append(a)
    plain=t.stack(read(v,t.cat(codes)).chunk(len(codes)),1)
    ext=t.stack(read(v,t.cat(branch)).chunk(len(branch)),1)
    out=t.cat([plain,ext],1)
    err=[]
    if check:
        image=white[None,:,None,None].expand(4,3,256,256).clone()
        image[:,:,:224,:224]=x[:4]
        q=v.conv1(image).flatten(2).transpose(1,2)
        err=[float((q[:,c]-z[:4]).abs().max()),float((out[:4,4]-read(v,q+p)).abs().max())]
        print('checks',err)
        assert max(err)<1e-4
    return out,err


@t.inference_mode()
def run(j,v):
    files=paths('sketchy_'+j)[3]
    verified(('p376_ce'+j+'.npz','ce_language'))
    Q=t.tensor(np.load('p376_ce'+j+'.npz')['q'],device='cuda')
    mu,sd=[t.tensor(z,device='cuda')[:,None,None] for z in (data.CLIP_MEAN,data.CLIP_STD)]
    out=[]
    start=time.monotonic()
    for raw in data.threaded_batches(Images(files),80,10,True):
        x=raw.cuda(non_blocking=True).permute(0,3,1,2).float().contiguous()/255
        q,e=grids(v,(x-mu)/sd,len(out)==0)
        if e:err=e
        out.append(q)
        if len(out)%60==0:print(j,len(out)*80,round(time.monotonic()-start,1))
    X=t.cat(out)
    diff=float((X[:,0]-Q).abs().max())
    assert diff<1e-4
    path=Path('canvas'+j+'.npy')
    assert not path.exists()
    np.save(path,X.cpu().numpy())
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    print(j,'canvas',digest)
    save('canvas_encode',j,dict(sha=digest,n=len(X),device=t.cuda.get_device_name(),
          peak=t.cuda.max_memory_allocated(),workers=10,seconds=time.monotonic()-start,
          errors=err,replay=diff))


if __name__=='__main__':
    init()
    v=load()
    for j in '12':run(j,v)
    print('DONE')
