"""Paired offsets in adjacent photo comparisons. Only evaluation sees labels."""
from pathlib import Path
import numpy as np
import torch as t
from torch.nn.functional import normalize as unit
from cond_grade import measure,load_base,interval
from selcore import save,init
from cr_propose import file_hash
from gallery import paths


def inputs(j):
    V,m=load_base(j)
    name='native_ce'+j+'.npz'
    assert file_hash(name) in Path('ce_native.log').read_text()
    archive=np.load(name)
    assert str(archive['rgb']) in Path('ce_tokens.log').read_text()
    return V,m,t.tensor(archive['q'],device='cuda'),t.tensor(archive['g'],device='cuda')


def fields(f,g,a,b):
    for tag in ['','center_']:
        if tag:
            mf,ma=g.mean(0),b.mean(0)
            f,g=unit(f-mf),unit(g-mf)
            a,b=unit(a-ma),unit(b-ma)
        d,c=unit(a-f),unit(b-g)
        for name,q,p in [('fp',f,g),('clip',a,b),('fp_clip',f,b),('clip_fp',a,g),
                         ('offset',d,c),('offset_fp',d,g),('fp_offset',f,c)]:
            yield tag+name,q,p


def report(rows,y):
    out={}
    for group,s in zip(['early','late'],rows):
        mask=s[:,0]>=0
        d=s[mask]
        out[group]=dict(n=int(mask.sum()),rates=d.mean(0).tolist(),
            vs_fp=[interval(a-d[:,0],y[mask]) for a in d.T])
    return out


@t.inference_mode()
def run(j):
    v,m,a,b=inputs(j)
    f=v[:,0].cuda()
    terms=list(fields(f,m.G,a,b))
    _,_,gl,_,yl=paths('sketchy_'+j)
    L,Y=gl.cuda(),yl.cuda()
    r=[]
    for i in range(0,len(Y),256):
        sl=slice(i,i+256)
        scores=t.stack([x[sl]@g.T for _,x,g in terms],1)
        order=scores[:,0].argsort(dim=1,descending=True,stable=True)[:,:1000]
        diff=scores.gather(2,order[:,None].expand(-1,len(terms),-1))
        diff=(diff[:,:,::2]-diff[:,:,1::2]).sign()
        rel=(L[order]==Y[sl,None]).float()
        target=rel[:,::2]-rel[:,1::2]
        acc=[]
        for s in (slice(None,100),slice(100,None)):
            yes=target[:,s]
            count=yes.abs().sum(1,keepdim=True)
            pct=50+50*(diff[:,:,s]*yes[:,None]).sum(2)/count.clamp_min(1)
            acc.append(t.where(count>0,pct,-1.))
        val=measure(scores,L,Y[sl],j)
        r.append(t.cat((val,t.stack(acc,2)),2).cpu())
    z=t.cat(r).double().numpy()
    assert np.isfinite(z).all()
    o=report(z[:,:,2:].transpose(2,0,1),yl.numpy())
    o.update(device=t.cuda.get_device_name(),n=len(Y),methods=[k for k,_,_ in terms],
             metrics=z[:,:,:2].mean(0).tolist())
    print(j,[(k,round(ap[0],2),round(p,2),round(s,2)) for k,ap,p,s in zip(
        o['methods'],o['metrics'],o['early']['rates'],o['late']['rates'])])
    save('pair_contrast',j,o)


if __name__=='__main__':
    init()
    for j in '12':run(j)
    print('DONE')
