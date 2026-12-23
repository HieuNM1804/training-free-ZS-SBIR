"""Continuous group odds AP upper bounds. Never returns or selects weights."""
from .radial import io,torch as t,np
from . import native_ties as nt,refine_measure as rm


def knots():
    # No infinite floating point odds: store a homogeneous pair (a,b).
    x=np.log(32520/601)
    h=np.r_[np.linspace(-20,0,321)[:-1],np.linspace(0,x,65),np.linspace(x,20,257)[1:]]
    K=np.r_[0.,np.exp(h),1.]
    B=np.ones_like(K);B[-1]=0
    return np.stack([K,B],1),321,385


def ap(v,hit):
    order=v.argsort(dim=-1,descending=True)
    y=hit.expand_as(v).gather(-1,order)
    rank=t.arange(1,v.size(-1)+1,device=v.device,dtype=t.float64)
    return ((y.cumsum(-1,dtype=t.int32)/rank)*y).sum(-1)/hit.sum(-1)


def upper(left,right,hit):
    # Monotone cast of outward endpoints. Extra representable step breaks ties toward positives.
    y=t.where(hit,t.maximum(left,right)*(1+1e-9),t.minimum(left,right)*(1-1e-9)).float()
    assert y.is_contiguous()
    y.view(t.int32).add_(hit.to(t.int32))
    return ap(y,hit)


@t.inference_mode()
def run():
    io.setup();r,c=nt.cached();T,mu=rm.bank(c)
    a,b=[(100*(c[k].cuda()@w.T)).softmax(1) for k,w in zip(('q','g'),T)]
    assert a.min()>0 and b.min()>0 and (len(a),len(b))==(14179,17100)
    A=a[:,:601].double()@b[:,:601].double().T
    B=t.zeros_like(A)
    # Partition the vocabulary only. All sums are nonnegative in double precision.
    for first in range(601,a.size(1),1536):
        sl=slice(first,first+1536)
        B.addmm_(a[:,sl].double(),b[:,sl].double().T)
        if first==601: print('blocked product started',flush=True)
    C=b[:,:601].double().sum(1);D=b[:,601:].double().sum(1)
    assert min(A.min(),B.min(),C.min(),D.min())>1e-85
    del a,b,T,c
    t.cuda.empty_cache()
    print('positive group products ready',flush=True)
    g=t.from_numpy(r['g']).cuda().long();y=g[t.from_numpy(r['s']).cuda()]
    k,l,h=knots();odds=t.from_numpy(k).cuda()
    def evaluate(a,b,i):
        u,v=odds[i].T[:,:,None,None]
        return (u*a+v*b)/(u*C+v*D)
    result=[];end=[]
    assert C.min()>0 and D.min()>0
    # Limit sort workspace. Compute an initial partition, then nested refinements.
    for i in range(0,len(A),256):
        sl=slice(i,i+256);hit=y[sl,None]==g
        v=evaluate(A[sl],B[sl],[l,h]);end.append(ap(v,hit))
    base=t.cat(end,1);print('continuous AP endpoints',base.mean(1).tolist(),flush=True)
    old=None;parts=[]
    for step in (8,4,2,1):
        ids=np.r_[0,1:len(k)-1:step,len(k)-1].astype(int)
        assert ids[1]==1 and ids[-2]==len(k)-2 and l in ids and h in ids
        subset=(ids[:-1]>=l)&(ids[1:]<=h);counts=[]
        for i in range(0,len(A),256):
            sl=slice(i,i+256);hit=(y[sl,None]==g);vs=[]
            for j in range(0,len(ids)-1,8):
                v=evaluate(A[sl],B[sl],ids[j:j+9]);vs.append(upper(v[:-1],v[1:],hit))
            counts.append(t.cat(vs).T.contiguous())
            if i%4096==0:print(step,i,flush=True)
        X=t.cat(counts);del counts
        if old is not None:
            ix=np.searchsorted(prev,ids[:-1],side='right')-1
            assert (X<=old[:,ix]+1e-10).all()
        assert (X[:,subset].max(1).values+1e-10>=base.max(0).values).all()
        prev=ids;old=X;rows=[]
        for m in (X,X[:,subset]):
            z=m.sum(0).max()/len(m);oracle=m.max(1).values
            cl=t.stack([oracle[y==j].sum() for j in range(25)])
            rows.append(t.cat([z[None],cl]).cpu().numpy())
        result.append(rows);parts.append(len(ids)-1)
        print('bound',step,rows[0][0],rows[1][0],flush=True)
        if step<8 and rows[0][0]<base[1].mean().item()+.015:break
    np.savez_compressed(io.OUT/'role_priorbound.npz',ub=result,intervals=parts,ap=base.cpu().numpy(),
        code=io.sha(__file__),rm=io.sha(rm.__file__),ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name())
if __name__=='__main__':run()
