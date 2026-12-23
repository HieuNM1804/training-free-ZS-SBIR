"""Allocate the exact change of AP by negative under fixed official rankings."""
from pathlib import Path
from .role_zsupport import io,metric,np,t,nt,rm
from . import role_zset as sets


def stats(scores,good,axis,jmax):
    order=((scores.cpu()+1)*.5).topk(scores.size(1),1).indices.cuda()
    hit=good.gather(1,order)
    stage=hit.cumsum(1)
    before=t.empty_like(order).scatter_(1,order,stage)
    ranks=t.empty_like(order).scatter_(1,order,axis.expand_as(hit))
    r=t.zeros(len(order),jmax+1,device=good.device,dtype=t.double)
    r.scatter_add_(1,stage*hit,axis.double().expand_as(hit)*hit)
    ap=((stage/axis.double())*hit).sum(1)/hit.sum(1)
    return before,r,ranks,ap


def flow(old,new,good):
    b,r,_,a=old
    c,s,_,e=new
    j=t.arange(r.shape[1],device=b.device,dtype=t.double)
    prefix=(j/(r*s*good.sum(1,keepdim=True)).clamp_min(1)).cumsum(1)
    cost=(prefix.gather(1,c)-prefix.gather(1,b)).masked_fill(good,0)
    return cost,(cost.sum(1)-(e-a)).abs().max()


@t.inference_mode()
def run():
    io.setup();t.set_num_threads(2)
    ref,c=nt.cached()
    T,mu=rm.bank(c)
    q,g=c['q'].cuda(),c['g'].cuda()
    Q,G=[rm.embed(v,a,mu,False) for v,a in zip((q,g),T)]
    P=rm.embed(g,T[1],mu,True)
    best=P.argmax(1)
    sharp=P.amax(1)
    y=t.from_numpy(ref['g']).long()
    src=t.from_numpy(ref['s']).long()
    Y=y[src]
    axis=t.arange(1,len(y)+1,device='cuda')
    jmax=int(y.bincount().max())
    keys=['weight','past200','past_half','past_all','past200_to_head',
          'photo_top_not_raised','photo_top_native','photo_top_p','mass_not_raised',
          'initial_positive_fraction','final_positive_fraction']
    out=t.zeros(25,2,3,len(keys),device='cuda',dtype=t.double)
    base=[];err=0.
    for block in range(0,len(q),512):
        a=rm.embed(q[block:block+512],T[0],mu,True)
        u,_=sets.transform(a,mu,'sketch')
        h,_=sets.transform(a,mu,'power')
        for i in range(0,len(a),64):
            l=block+i
            sl=slice(l,l+64)
            sub=slice(i,i+64)
            old=Q[sl]@G.T
            k=u[sub]@P.T
            r=h[sub]@P.T
            # Only statistic of the fixed scores. No labels in the descriptors.
            low=(a[sub]<=mu)
            parts=[((v[sub]*low)@P.T).double() for v in (u,h)]
            labels=Y[sl].cuda()
            good=(y.cuda()==labels[:,None])
            m=good.sum(1,keepdim=True)
            start=stats(old,good,axis,jmax)
            before,_,r0,_=start
            aps=[start[-1]]
            for z,mat in enumerate((k,r)):
                end=stats(mat,good,axis,jmax)
                aps.append(end[-1])
                delta,e=flow(start,end,good)
                err=max(err,float(e))
                fraction=parts[z]/mat.double()
                assert fraction.isfinite().all() and fraction.max()<1.0002
                data=t.stack([t.ones_like(good),r0>200,2*before>m,before==m,
                              (r0>200)&(end[2]<=200),low[:,best],(best>=601).expand_as(good),
                              sharp.expand_as(good),fraction,before.double()/m,end[0].double()/m],2)
                weights=t.stack([delta.clamp_min(0),(-delta).clamp_min(0),
                                 (~good).double()/(~good).sum(1,keepdim=True)],2)
                v=weights.mT@data
                out[:,z].index_add_(0,labels,v)
            base.append(t.stack(aps,1).cpu())
        if block%4096==0:
            print(block,err,flush=True)
    assert err<1.e-10
    totals=t.cat(base).numpy()
    print(totals.mean(0),err,flush=True)
    np.savez_compressed(io.OUT/(Path(__file__).stem+'.npz'),sums=out.cpu().numpy(),keys=keys,err=err,
            g=y.numpy(),src=src.numpy(),ap=totals.astype('float32'),body=io.sha(sets.__file__),
            nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),ck=io.visual.CHECKPOINT_SHA,cache=ref['cache'],
            ref=io.sha(io.OUT/'native_support.npz'),seed=42,code=io.sha(__file__),gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
