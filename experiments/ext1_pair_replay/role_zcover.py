"""Unrounded bracketing for diagnosis only. Never change official rankings."""
from pathlib import Path
from .role_zsupport import io,metric,np,t,nt,rm,prep,maximum,evidence
from . import role_zsupport as support, role_zset as sets


def precision(k,good):
    order=((k.cpu()+1)*.5).topk(k.size(1),1).indices.cuda()
    hit=good.gather(1,order)
    denom=t.arange(1,order.size(1)+1,device=k.device)
    ppv=hit.cumsum(1).double()/denom
    rank=t.empty_like(order).scatter_(1,order,denom.expand_as(order))
    return t.empty_like(ppv).scatter_(1,order,ppv),rank


def bracket(k,good,row,col):
    v,idx=k.masked_fill(good,t.inf).sort(1)
    probe=k.contiguous()
    left=t.searchsorted(v,probe)[row,col]
    right=t.searchsorted(v,probe,right=True)[row,col]
    size=(~good).sum(1)[row]
    j=idx[row,left]
    a=idx[row,(left-1).clamp_min(0)]
    valid=(left==right)&(left>0)&(right<size)
    return valid,j,a,left==0,right==size,left!=right


def bins(k,good,r,c):
    old=bracket((k+1)*.5,good,r,c)[0]
    ready,j,a,low,high,tied=bracket(k,good,r,c)
    assert (ready|~old).all()
    flags=t.stack([old,ready&~old,high&~tied,low&~tied,tied],1)
    assert (flags.sum(1)==1).all()
    return flags,ready,t.stack([c,j,a],1)


def evaluate(ks,good):
    r,j=good.nonzero(as_tuple=True)
    m=good.sum(1)[r]
    flags,valid,idx=bins(ks[0],good,r,j)
    ps=[];hs=[];aps=[]
    for k in ks:
        a,rank=precision(k,good)
        p=a[r,j]/m
        ps.append(p)
        hs.append(p*(rank[r,j]<=200))
        aps.append(t.zeros(len(good),dtype=t.double,device=k.device).index_add_(0,r,p))
    vals=[1./m.double(),1./m.double()-ps[0],ps[0],hs[0],ps[0]-hs[0]]
    for p,h in zip(ps[1:],hs[1:]):
        delta=p-ps[0]
        vals.extend([delta,delta.clamp_min(0),delta.clamp_max(0),h-hs[0],delta-h+hs[0]])
    return r,flags,valid,idx,t.stack(vals,1),t.stack(aps,1)


@t.inference_mode()
def run():
    io.setup();t.set_num_threads(2)
    ref,c=nt.cached()
    T,mu=rm.bank(c)
    q,g=c['q'].cuda(),c['g'].cuda()
    Q,G=[rm.embed(x,a,mu,False).contiguous() for x,a in zip((q,g),T)]
    P=rm.embed(g,T[1],mu,True)
    qt=prep(q,Q,T[0],mu)
    gt=prep(g,G,T[1],mu)
    gl=t.from_numpy(ref['g']).long()
    src=t.from_numpy(ref['s']).long()
    y=gl[src]
    # Checksums allow per-query comparisons against the already completed runs.
    baselines=[io.OUT/(k+'.npz') for k in ['role_zwinner','role_zset','role_zset_ctrl','role_zsupport']]
    base=np.column_stack([np.load(baselines[0])['baseline'][:,0],np.load(baselines[1])['ap'][0,:,0],
                          np.load(baselines[2])['ap'][1,:,0]])
    groups=['previous','additional','above','below','tied']
    tags=['mass','loss','ap','head','tail']+[mode+'_'+z for mode in ['set','power']
          for z in ('net','gain','damage','head','tail')]
    names=['HQ','LQ','HG','logpG','LG','share','R','G','set','power','residual']
    total=t.zeros(25,5,len(tags),dtype=t.double,device='cuda')
    count=t.zeros(25,5,dtype=t.long,device='cuda')
    scores=t.zeros(25,2,3,1+2*len(names),device='cuda',dtype=t.double)
    nbr=t.zeros(25,2,3,dtype=t.long,device='cuda')
    vals=[];err=[]
    for start in range(0,len(Q),512):
        block=slice(start,start+512)
        a=rm.embed(q[block],T[0],mu,True)
        U,_=sets.transform(a,mu,'sketch')
        V,_=sets.transform(a,mu,'power')
        for i in range(0,len(a),64):
            l=start+i
            sl=slice(l,l+64)
            ks=[Q[sl]@G.T,U[i:i+64]@P.T,V[i:i+64]@P.T]
            labels=y[sl]
            good=(labels[:,None]==gl).cuda()
            row,flags,valid,idx,data,ap=evaluate(ks,good)
            vals.append(ap.cpu())
            err.append(abs(ap.cpu().numpy()-base[sl]).max(0))
            cats=labels.cuda()[row]
            for k in cats.unique().tolist():
                use=cats==k
                count[k]+=flags[use].sum(0)
                total[k]+=flags[use].double().T@data[use]
            if not valid.any():
                continue
            flag=flags[valid,:2]
            rows=row[valid]
            j=idx[valid]
            cls=cats[valid]
            wt=data[valid,1]
            logits=[mat[rows[:,None],j].double().log() for mat in ks]
            A=logits[0]
            b=(A[:,0]-A[:,2])/(A[:,1]-A[:,2])
            assert ((b>0)&(b<1)).all()
            rr=rows[:,None].expand_as(j).reshape(-1)+l
            jj=j.flatten()
            w,dot=maximum(Q,G,rr,jj)
            mq=evidence(qt,rr,w)
            mg=evidence(gt,jj,w)
            v=(Q[rr,w]*G[jj,w]).double()
            R=(dot-v).log()
            u=t.stack([mq[:,0],mq[:,2],mg[:,0],mg[:,3],mg[:,2],v/dot,R,R-mg[:,5],
                       logits[1].flatten(),logits[2].flatten(),A.flatten()],1)
            u=u.view(-1,3,len(names))
            delta=u[:,0]-(b[:,None]*u[:,1]+(1-b[:,None])*u[:,2])
            assert delta.isfinite().all() and delta[:,-1].abs().max()<1.e-10
            delta[:,-1]=0
            ids=w.view(-1,3)
            same=(ids[:,[0]]==ids[:,1:])
            same3=same.all(1)
            delta[same3,:2]=0
            old=ids<601
            different=(~same).all(1)&(old[:,[0]]==old[:,1:]).all(1)
            strata=t.stack([t.ones_like(same3),same3,different],1)
            filter=flag[:,:,None]&strata[:,None,:]
            h=t.cat([t.ones_like(b[:,None]),delta,delta.sign()],1)
            for k in cls.unique().tolist():
                use=cls==k
                scores[k]+=t.einsum('rkf,rv->kfv',filter[use].double(),h[use]*wt[use,None])
                nbr[k]+=filter[use].sum(0)
        if start%4096==0:
            print(start,count.sum(0).tolist(),np.max(err,0),flush=True)
    assert np.max(err)<1.e-6
    print('groups',count.sum(0),total.sum(0),flush=True)
    np.savez_compressed(io.OUT/(Path(__file__).stem+'.npz'),counts=count.cpu().numpy(),sums=total.cpu().numpy(),
                 pairs=nbr.cpu().numpy(),deltas=scores.cpu().numpy(),tags=tags,names=names,groups=groups,
                 g=gl.numpy(),src=src.numpy(),err=np.max(err,0),seed=42,prior=[io.sha(x) for x in baselines],
                 code=io.sha(__file__),support=io.sha(support.__file__),sets=io.sha(sets.__file__),
                 rm=io.sha(rm.__file__),nt=io.sha(nt.__file__),ck=io.visual.CHECKPOINT_SHA,cache=ref['cache'],
                 ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name())


if __name__=='__main__':
    run()
