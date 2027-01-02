"""Exact pixel intervention before any attention. Cache only on the notebook host."""
from arrange_encode import read,load,data,paths,Images
from direct_core import t,np,init,save,verified
from pathlib import Path
import hashlib,time


def erase(v,raw,check=False):
    mu,sd=[t.tensor(x,device='cuda')[:,None,None] for x in (data.CLIP_MEAN,data.CLIP_STD)]
    rgb=raw.permute(0,3,1,2).contiguous().float()/255
    x=(rgb-mu)/sd
    ink=(rgb[:,0]*.299+rgb[:,1]*.587+rgb[:,2]*.114)<128/255
    active=ink.view(len(x),7,32,7,32).any((2,4)).flatten(1)
    pos=v.positional_embedding[1:]
    patches=v.conv1(x).flatten(2).transpose(1,2)
    blank=v.conv1(((1-mu)/sd)[None].expand(1,3,224,224).contiguous()).flatten(2).transpose(1,2)
    a,b=t.where(active)
    base=read(v,patches+pos)
    out=base[:,None].expand(-1,49,-1).clone()
    for i in range(0,len(a),384):
        r,k=a[i:i+384],b[i:i+384]
        partial=patches[r]
        partial[t.arange(len(k),device=k.device),k]=blank[0,k]
        out[r,k]=read(v,partial+pos)
    err=[]
    if check and len(a):
        sel=t.linspace(0,len(a)-1,11,device=a.device).long()
        r,k=a[sel],b[sel]
        actual=x[r]
        for i,j in enumerate(k.tolist()):
            y,u=32*(j//7),32*(j%7)
            actual[i,:,y:y+32,u:u+32]=(1-mu)/sd
        literal=read(v,v.conv1(actual).flatten(2).transpose(1,2)+pos)
        e=erase(v,raw[r[:1]],False)
        rev=erase(v,raw[t.cat([r.flip(0),r])],False)
        err=[float((literal-out[r,k]).abs().max()),float((e[1][0]-out[r[0]]).abs().max()),
             float((rev[1]-out[t.cat([r.flip(0),r])]).abs().max())]
        assert max(err)<1e-4
    return base,out,active,err


@t.inference_mode()
def run(v,j):
    start=time.monotonic()
    file='p376_ce'+j+'.npz'
    digest=verified((file,'ce_language'))
    q=t.tensor(np.load(file)['q'],device='cuda')
    h=hashlib.sha256()
    files=paths('sketchy_'+j)[3]
    n=0
    keep=[]
    for raw in data.threaded_batches(Images(files),96,10,True):
        h.update(raw.numpy())
        z=erase(v,raw.cuda(non_blocking=True),n==0)
        if not n:checks=z[3]
        keep.append(z[:3])
        n+=len(raw)
        if n%1536==0:print(j,n,round(time.monotonic()-start,1))
    base,out,mask=[t.cat(vv) for vv in zip(*keep)]
    assert n==len(q) and h.hexdigest() in Path('ce_tokens.log').read_text()
    replay=float((base-q).abs().max())
    assert replay<1e-4 and (out.norm(dim=2)-1).abs().max()<1e-4
    path=Path('erase'+j+'.npz')
    assert not path.exists()
    np.savez(path,q=base.cpu().numpy(),removed=out.cpu().numpy(),active=mask.cpu().numpy())
    with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    print(j,sha)
    save('stroke_erase',j,dict(sha=sha,p376=digest,sketch=h.hexdigest(),n=n,errors=checks,replay=replay,
        workers=10,passes=int(mask.sum()),empty=int((~mask.any(1)).sum()),seconds=time.monotonic()-start,
        peak=t.cuda.max_memory_allocated(),device=t.cuda.get_device_name()))


if __name__=='__main__':
    init()
    v=load()
    for j in '12':run(v,j)
    print('DONE')
