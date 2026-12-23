"""Ext-1, post-ranking tests of support from the remaining text coordinates."""
from pathlib import Path
import cupy as cp
from .radial import torch as t,np,io,metric,normalize
from . import native_ties as nt,refine_measure as rm

# Read only selected pairs. FP64 sum, FP32 products, deterministic id on ties.
leader = cp.RawKernel(r'''
extern "C" __global__ void peak(const float* Q,const float* G,const int* I,
 const int* J,int* A,double* S,int L,int N){
 int lane=threadIdx.x%32, h=blockIdx.x*4+threadIdx.x/32;
 if(h>=N)return;
 int i=I[h],j=J[h],id=-1;
 double total=0;
 float best=-1;
 for(int k=lane;k<L;k+=32){
   float v=Q[i*L+k]*G[j*L+k];
   total+=double(v);
   if(v>best){best=v;id=k;}
 }
 for(int k=16;k;k/=2){
   float b=__shfl_down_sync(0xffffffff,best,k);
   int u=__shfl_down_sync(0xffffffff,id,k);
   if(b>best||(b==best&&u<id)){best=b;id=u;}
   total+=__shfl_down_sync(0xffffffff,total,k);
 }
 if(!lane){A[h]=id;S[h]=total;}
}''','peak')


def maximum(Q,G,i,j):
    n=len(i)
    if not n:
        return i,i.double()
    a=t.empty_like(i,dtype=t.int);s=t.empty_like(i,dtype=t.double)
    seq=[Q,G,i.int().contiguous(),j.int().contiguous(),a,s]
    assert all(v.is_contiguous() for v in seq)
    args=tuple(np.uint64(v.data_ptr()) for v in seq)+(np.int32(Q.size(1)),np.int32(n))
    with cp.cuda.ExternalStream(t.cuda.current_stream().cuda_stream):
        leader(((n+3)//4,),(128,),args)
    return a.long(),s


def prep(x,Z,T,mu):
    v=normalize(x.double(),dim=1)
    T=T.double()
    m=mu.double()/mu.double().sum()
    center=m@T
    U=T-center
    scale=(mu.min()/mu).sqrt().double()
    den=[];avg=[]
    for batch in Z.split(256):
        p=batch.double()/scale
        d=p.sum(1)
        den.append(d)
        avg.append((p/d[:,None])@U)
    return v,Z,T,U,scale,t.cat(den),t.cat(avg)


def angles(x,u,m,p):
    def dot(a,b):
        return (a*b).sum(1)
    r=m-p[:,None]*u
    ux=dot(u,x);rx=dot(r,x)
    def cosine(a,b):
        return dot(normalize(a,dim=-1),normalize(b,dim=-1))
    return cosine(u-ux[:,None]*x,r-rx[:,None]*x),cosine(u,r)


def evidence(prep,rows,indices):
    v,z,T,U,scale,den,avg=prep
    out=[]
    for h,i in zip(rows.split(16384),indices.split(16384)):
        p=z[h,i].double()/scale[i]/den[h]
        x=v[h];u=U[i]
        a,b=angles(x,u,avg[h],p)
        logit=100*(T[i]*x).sum(1)
        centered=100*(u*x).sum(1)
        out.append(t.stack([a,b,logit,p.log(),centered,t.log1p(-p)],1))
    return t.cat(out)


def pairs(k,truth):
    v,o=((k.cpu()+1)*.5).topk(k.size(1),dim=1,sorted=True)
    o=o.cuda()
    v=v.cuda()
    ok=truth.gather(1,o)
    n=ok.sum(1)
    h,j=ok.nonzero(as_tuple=True)
    cost=1.-ok.cumsum(1)[h,j].double()/(j+1)
    wt=t.stack([cost/n[h],1./n[h].double()],1)
    total=t.zeros(len(k),2,device=k.device,dtype=t.double).index_add_(0,h,wt)
    r=t.arange(ok.shape[1],device=k.device).expand_as(ok)
    l=t.where(ok,-1,r).cummax(1).values[h,j]
    u=t.where(ok,r.size(1),r).flip(1).cummin(1).values.flip(1)[h,j]
    mask=(l>=0)&(u<ok.size(1))
    l=l.clamp_min(0);u=u.clamp_max(ok.size(1)-1)
    mask &= (v[h,l]>v[h,j])&(v[h,u]<v[h,j])
    h,j,l,u,wt=[w[mask] for w in (h,j,l,u,wt)]
    idx=t.stack([o[h,w] for w in (j,l,u)],1)
    logs=k[h[:,None],idx].double().log()
    gap=logs[:,1]-logs[:,2]
    b=(logs[:,0]-logs[:,2])/gap
    assert ((b>0)&(b<1)).all()
    return h,idx,wt,total,b,gap


@t.inference_mode()
def run():
    io.setup();t.set_num_threads(2)
    ref,c=nt.cached()
    T,mu=rm.bank(c)
    q,g=c['q'].cuda(),c['g'].cuda()
    Q,G=[rm.embed(x,a,mu,False).contiguous() for x,a in zip((q,g),T)]
    qt=prep(q,Q,T[0],mu)
    gt=prep(g,G,T[1],mu)
    y=t.from_numpy(ref['g']).long()
    src=t.from_numpy(ref['s']).long()
    labels=y[src]
    groups=['all','same','different_same_prior','different','same_close_share']
    keys=['HQ','HQ_raw','LQ','logpQ','centerQ','log1mQ',
          'HG','HG_raw','LG','logpG','centerG','log1mG',
          'share','R','G','match_log','HQ_minus_raw','HG_minus_raw']
    shape=(25,2,2,len(groups),1+2*len(keys))
    results=t.zeros(shape,device='cuda',dtype=t.double)
    counts=t.zeros(25,2,len(groups),device='cuda',dtype=t.long)
    sums=[];ap=[];errors=[]
    for l in range(0,len(Q),64):
        sl=slice(l,l+64)
        k=Q[sl]@G.T
        # Labels enter only after scoring.
        correct=(labels[sl,None]==y).cuda()
        row,j,weight,total,b,gap=pairs(k,correct)
        sums.append(total.cpu())
        score=metric.evaluate.batched_metrics(k.cpu(),labels[sl],y,0,100)
        ap.append(score[:,0])
        errors.append(float(abs(1-total[:,0].cpu()-score[:,0]).max()))
        i=row[:,None].expand_as(j).reshape(-1)+l
        jj=j.flatten()
        if not len(i):
            continue
        word,dot=maximum(Q,G,i,jj)
        val=(Q[i,word]*G[jj,word]).double()
        if l%4096==0:
            test=slice(0,13)
            full=Q[i[test]]*G[jj[test]]
            assert t.equal(word[test],full.argmax(1))
            t.testing.assert_close(dot[test],full.double().sum(1),rtol=1.e-10,atol=1.e-15)
            print(l,len(i),max(errors),flush=True)
        a=evidence(qt,i,word)
        bphoto=evidence(gt,jj,word)
        R=(dot-val).log()
        H=R-bphoto[:,5]
        rest=t.stack([val/dot,R,H,k[row[:,None],j].flatten().double().log(),
                      a[:,0]-a[:,1],bphoto[:,0]-bphoto[:,1]],1)
        data=t.cat([a,bphoto,rest],1).view(-1,3,len(keys))
        assert data.isfinite().all()
        delta=data[:,0]-(b[:,None]*data[:,1]+(1-b[:,None])*data[:,2])
        assert delta[:,15].abs().max()<1.e-10
        delta[:,15]=0
        # Equal image/word inputs give the identical query-side statistic.
        same=(word.view(-1,3)[:,[0]]==word.view(-1,3)[:,1:])
        shift=same.all(1)
        delta[shift,:6]=0
        delta[shift,16]=0
        roles=word.view(-1,3)<601
        equal=(roles[:,[0]]==roles[:,1:]).all(1)
        diff=(~same).all(1)
        matched=(data[:,:,12]-data[:,[0],12]).abs().amax(1)<=.05
        masks=t.stack([t.ones_like(shift),shift,diff&equal,diff,shift&matched],1)
        strata=t.stack([t.ones_like(shift),gap<=.1],1)
        flags=strata[:,:,None]&masks[:,None,:]
        values=t.cat([t.ones_like(delta[:,:1]),delta,delta.sign()],1)
        tags=labels[sl].cuda()[row]
        for label in tags.unique().tolist():
            keep=tags==label
            results[label]+=t.einsum('rk,rij,rv->kijv',weight[keep],flags[keep].double(),values[keep])
            counts[label]+=flags[keep].sum(0)
    assert max(errors)<1.e-6
    print('counts',counts.sum(0).cpu(),flush=True)
    np.savez_compressed(io.OUT/(Path(__file__).stem+'.npz'),sums=results.cpu().numpy(),
            counts=counts.cpu().numpy(),ap=t.cat(ap).numpy(),totals=t.cat(sums).numpy(),
            err=max(errors),g=y.numpy(),src=src.numpy(),keys=keys,groups=groups,seed=42,
            ck=io.visual.CHECKPOINT_SHA,ref=io.sha(io.OUT/'native_support.npz'),cache=ref['cache'],
            nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),ev=io.sha(metric.evaluate.__file__),
            gpu=t.cuda.get_device_name(),code=io.sha(__file__))


if __name__=='__main__':
    run()
