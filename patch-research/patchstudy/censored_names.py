"""Tight extrema of one sketch response under a top-k constrained simplex."""
import torch as t


def pack(p,k=16):
    a,y=p.topk(k,1)
    return y.to(t.int16),a.half()


def unpack(code,n):
    y,a=code
    p=a.float()
    total=p.sum(1)
    cap=p[:,-1]
    assert (cap>0).all()
    scale=t.minimum(total.reciprocal(),t.maximum(t.ones_like(cap),(total+(n-p.shape[1])*cap).reciprocal()))
    return y.int().bitwise_and(65535).long(),p*scale[:,None],scale


def prepare(q):
    v,idx=q.sort(dim=1,descending=True,stable=True)
    pos=t.empty_like(idx).scatter_(1,idx,t.arange(q.shape[1],device=q.device).expand_as(idx))
    return q,v,pos


def side(v,positions,selected,cap,r):
    n=v.shape[1]
    k=positions.shape[-1]
    limit=n-k
    nfull=(r/cap).floor().long().clamp(0,limit-1)
    extra=(r-nfull*cap).clamp_min(0)
    # j-th removed index has exactly position-j survivors before it, indexed from 0.
    earlier=(positions.sort(-1).values-t.arange(k,device=v.device)<=nfull[:,None]).sum(-1)
    boundary=nfull+earlier
    prefix=t.nn.functional.pad(v.cumsum(1),(1,0))
    drop=(selected*(positions<boundary[:,:,None])).sum(-1)
    reached=prefix.gather(1,boundary)-drop
    return cap*reached.clamp_min(0)+extra*v.gather(1,boundary)


def score(prepared,y,p):
    q,v,pos=prepared
    b=p.sum(1)
    cap=p[:,-1]
    r=(1-b).clamp_min(0)
    sel=q[:,y]
    ranks=pos[:,y]
    head=(sel*p).sum(-1)
    x=head+side(v,ranks,sel,cap,r)
    a=head+side(v.flip(1),len(v[0])-1-ranks,sel,cap,r)
    e=head+r*(1-sel.sum(-1)).clamp_min(0)/(q.shape[1]-y.shape[1])
    # Without a cap any residual weight can be placed on one remaining name.
    nocap=t.where(r>0,r,t.ones_like(r))
    low=head+side(v.flip(1),len(v[0])-1-ranks,sel,nocap,r)
    high=head+side(v,ranks,sel,nocap,r)
    return dict(head=head,norm=head/b,expected=e,L=a,U=x,mid=(a+x)/2,
                test=a.sqrt()*x.sqrt(),free=low.sqrt()*high.sqrt())


def compact(prepared,code):
    y,p,scale=unpack(code,prepared[0].shape[1])
    return score(prepared,y,p)['test'],scale


def toy():
    g=t.Generator(device='cuda').manual_seed(42)
    checks=[]
    for n,k in [(17,1),(19,16),(31,3),(101,16)]:
        q=t.rand((23,n),device='cuda',dtype=t.float64,generator=g)
        p=t.rand((13,n),device='cuda',dtype=t.float64,generator=g)
        q[0]=1
        q[1,3:]=1
        p[0]=1
        p[1,k:]=0
        p[2,-1]=100
        p[3]=p[3].square()
        q/=q.sum(1,keepdim=True)
        p/=p.sum(1,keepdim=True)
        a,y=p.topk(k,1)
        out=score(prepare(q),y,a)
        drop=t.zeros_like(p,dtype=t.bool).scatter_(1,y,True)
        left=q[:,None,:].expand(-1,len(y),-1).masked_select(~drop).view(len(q),len(y),-1)
        r=(1-a.sum(1)).clamp_min(0)
        for key,cap in [('L',a[:,-1]),('U',a[:,-1]),('free',r)]:
            weight=(r[:,None]-cap[:,None]*t.arange(n-k,device=q.device)).clamp_min(0).minimum(cap[:,None])
            def bound(desc):
                return out['head']+(left.sort(-1,descending=desc).values*weight).sum(-1)
            ref=bound(False) if key=='L' else bound(True)
            if key=='free':ref=(ref*bound(False)).sqrt()
            checks.append(float((ref-out[key]).abs().max()))
        checks.append(float((out['L']-q@p.T).clamp_min(0).max()))
        checks.append(float((q@p.T-out['U']).clamp_min(0).max()))
    assert max(checks)<1e-10
    return dict(cases=4*23*13,max_abs=max(checks))
