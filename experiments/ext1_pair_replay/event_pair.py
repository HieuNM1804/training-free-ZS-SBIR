"""Only evaluate conditional evidence for a second distinct label. No retrieval changes."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm

def bracket(score,other,valid,positive):
    # score is log dot. other has numerator and denominator log factors.
    neg,order=score.masked_fill(~valid,torch.inf).sort(dim=1,stable=True)
    row,col=positive.nonzero(as_tuple=True)
    n0=torch.bincount(row,minlength=len(score))
    left=torch.searchsorted(neg,score.contiguous()).long()[row,col]
    right=torch.searchsorted(neg,score.contiguous(),right=True).long()[row,col]
    eq=right>left
    keep=eq|((left>0)&(left<valid.sum(1)[row]))
    row,col,left,right,eq=[v[keep] for v in (row,col,left,right,eq)]
    n=torch.bincount(row,minlength=len(score))
    def avg(v):
        return v.new_zeros(len(score)).scatter_add_(0,row,v.double())/n.clamp_min(1)
    low=(left-1).clamp_min(0)
    high=left
    lo=neg[row,low];hi=neg[row,high]
    weight=torch.where(eq,0.,(score[row,col]-lo)/(hi-lo))
    assert not weight.numel() or (weight.min()>=0 and weight.max()<=1)
    out=[n0.double(),n.double(),avg(eq.double()),avg(torch.where(eq,0.,hi-lo))]
    parts=[]
    for V in other:
        h=V.gather(1,order)
        expect=(1-weight)*h[row,low]+weight*h[row,high]
        if eq.any():
            pre=torch.nn.functional.pad(h.cumsum(1),(1,0))
            expect=torch.where(eq,(pre[row,right]-pre[row,left])/(right-left).clamp_min(1),expect)
        parts.append(V[row,col]-expect)
    for delta in (parts[0],parts[1],parts[0]-parts[1]):
        out.extend([avg(delta),avg(.5+.5*delta.sign())])
    return torch.stack(out,1)

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    Q=rm.embed(c['q'].cuda(),T[0],mu,False)
    G=rm.embed(c['g'].cuda(),T[1],mu,False)
    suffix=[]
    for v in G.split(256):
        p=v.double()*mu.double().sqrt()
        p=p/p.sum(1,keepdim=True)
        suffix.append((p*(1-p)).sum(1).log())
    d=torch.cat(suffix)
    G=G.double();G2=G.square()
    g=torch.from_numpy(r['g']).long().cuda();s=torch.from_numpy(r['s']).long().cuda()
    y=g[s];has=torch.bincount(s,minlength=len(g))>0
    assert torch.bincount(g[has]).eq(100).all()
    source=torch.stack([torch.where(has&(g==j))[0] for j in range(25)])
    reports=[];mins=[];error=0.
    for l in range(0,len(Q),128):
        sl=slice(l,l+128)
        q=Q[sl].double();v=q@G.T
        diversity=1-(q.square()@G2.T)/v.square()
        assert diversity.min()>0
        mins.append(float(diversity.min()))
        if l%2048==0:
            w=q*G[s[sl]];w=w/w.sum(1,keepdim=True)
            error=max(error,float(((w*(1-w)).sum(1)-diversity.gather(1,s[sl,None]).flatten()).abs().max()))
            print(l,min(mins),error,flush=True)
        score=v.log();parts=[diversity.log(),d.expand_as(v)]
        ok=g==y[sl,None]
        a=bracket(score,parts,~ok,ok)
        ids=source[y[sl]];own=ids==s[sl,None]
        b=bracket(score.gather(1,ids),[t.gather(1,ids) for t in parts],~own,own)
        reports.append(torch.stack([a,b],1).cpu())
    x=torch.cat(reports).numpy()
    print(x.mean(0),flush=True)
    np.savez_compressed(io.OUT/'event_pair.npz',x=x,err=error,minimum=min(mins),
        ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),
        code=io.sha(__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
