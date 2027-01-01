"""Polar factors of the centered position matrix, independent of all photos."""
from direct_core import features,labels,post,evaluate,init,save,t,np,verified,interval
from arrange_encode import read,data,load,paths,Images
from second_order import compare
from pathlib import Path
import torch.nn.functional as fn
import time


def positions(v):
    p=v.positional_embedding[1:]
    r=fn.interpolate(p.T.reshape(1,768,7,7),(8,8),mode='bicubic',align_corners=False)[:,:,:7,:7].flatten(2)[0].T
    p,r=[x.double()-x.double().mean(1,keepdim=True) for x in [p,r]]
    def factors(x):
        a,s,b=t.linalg.svd(x,full_matrices=False)
        u=a@b
        d=(a*s)@a.T
        e=float((u@u.T-t.eye(len(p),device=x.device)).abs().max())
        check=float((d@u-x).abs().max())
        assert e<1e-10 and check<1e-10 and s.min()>1e-8
        return d,u,[e,check,float(s.max()/s.min())]
    a,b,pe=factors(p)
    c,d,re=factors(r)
    pos=t.stack([p,r,c@b,a@d,fn.normalize(p)*r.norm(dim=1,keepdim=True),fn.normalize(r)*p.norm(dim=1,keepdim=True)])
    gram=pos@pos.mT
    diff=float(t.max((gram[[0,1]]-gram[[3,2]]).abs()))
    assert diff<1e-10
    data=dict(pe=pe,re=re,diff=diff,cosine=(fn.normalize(pos,dim=2)*fn.normalize(p)).sum(2).mean(1).tolist(),
              norm=pos.norm(dim=2).mean(1).tolist(),max_change=float((p-r).abs().max()))
    assert abs(data['cosine'][0]-1)<1e-10 and max(map(abs,data['cosine']))<1+1e-10
    return pos.float(),data


def encode(v,files,P,ref):
    t0=time.monotonic()
    mu,sd=[t.tensor(z,device='cuda')[:,None,None] for z in (data.CLIP_MEAN,data.CLIP_STD)]
    out=[]
    for raw in data.threaded_batches(Images(files),96,10,True):
        x=raw.cuda(non_blocking=True).permute(0,3,1,2).float().contiguous()/255
        z=v.conv1((x-mu)/sd).flatten(2).transpose(1,2)
        u=read(v,(z[None]+P[2:,None]).flatten(0,1))
        if len(out)==0:
            a=read(v,(z[None]+P[:2,None]).flatten(0,1))
            err=(t.stack(a.chunk(2),1)-ref[:len(z),:2]).abs().max().item()
            replay=(read(v,z[:1]+P[2])-u[:1]).abs().max().item()
            print('replay',err,replay)
            assert max(err,replay)<1e-4
        out.append(t.stack(u.chunk(4),1))
        if len(out)%64==0:print(len(out)*96,time.monotonic()-t0)
    return t.cat(out),dict(err=err,replay=replay,seconds=time.monotonic()-t0)


@t.inference_mode()
def run(v,j):
    F,H,Q,B,T,V,hashes=features(j)
    path=Path('canvas'+j+'.npy')
    digest=verified((path,'canvas_encode'))
    ref=t.tensor(np.load(path),device='cuda')
    pos,checks=positions(v)
    x,stats=encode(v,paths('sketchy_'+j)[3],pos,ref)
    vec=t.cat([ref[:,:2],x],1)
    sims=(vec*vec[:,:1]).sum(2).mean(0)
    keys=['orig','interp','gram','axes','length','direction']
    names,L,Y,pi=labels(j)
    U=T.double()
    P=post(B.double(),U)
    rows={}
    for i in range(0,len(Y),512):
        sl=slice(i,i+512)
        for k,f in zip(keys,vec[sl].unbind(1)):
            s=post(f.double(),U)@P.T
            rows.setdefault(k,[]).append(evaluate(s[:,pi],L,Y[sl],j).cpu())
    a={k:t.cat(l).double().numpy() for k,l in rows.items()}
    y=Y.cpu().numpy()
    o=compare(a,y,'orig')
    fact={}
    for s1,s2 in [('gram','axes'),('length','direction')]:
        change=a['interp']-a['orig']
        left=(a[s1]-a[s2]+change)/2
        for k,tbl in [(s1,left),(s2,change-left)]:
            fact[k]=[interval(tbl[:,i],y) for i in [0,2,3]]
    o.update(inputs=hashes,canvas=digest,features=sims.tolist(),factors=fact,positions=checks,
             device=t.cuda.get_device_name(),peak=t.cuda.max_memory_allocated(),workers=10,**stats)
    print(j,{k:round(x[0],3) for k,x in o['metrics'].items()},sims.tolist())
    print(j,{k:x[0] for k,x in fact.items()})
    save('position_factors',j,o)


if __name__=='__main__':
    init()
    model=load()
    for j in '12':run(model,j)
    print('DONE')
