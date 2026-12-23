"""Are apparent two-name matches on negatives concentrated on synonymous tokens?"""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm,distinct_pair as dp

def separation(q,G,rows,cols,T):
    # T is concatenated across two templates. Tail renormalization excludes the single maximum.
    out=[];top=[];err=0.
    for l in range(0,len(rows),768):
        sl=slice(l,l+768)
        v=q[rows[sl]]*G[cols[sl]]
        a,b=v.topk(2,dim=1).indices.T
        v.scatter_(1,a[:,None],0.)
        v/=v.sum(1,keepdim=True)
        # Limit fp32 accumulation to blocks of 512, then reduce in double.
        padded=torch.nn.functional.pad(v.float(),(0,33280-v.size(1)))
        h=torch.bmm(padded.view(len(v),65,512).transpose(0,1),T[1]).sum(0,dtype=torch.double)
        def distance(y):
            return 1-(T[0][a].double()*y.double()).view(-1,2,512).sum(2)
        out.append(torch.cat([distance(h),distance(T[0][b])],1));top.append(a)
        if l==0 and len(v):
            ref=(v[0]@T[0].double()).view(2,512)
            ref=1-(ref*T[0][a[0]].view(2,512)).sum(1)
            err=float((ref-out[-1][0,:2]).abs().max())
    return torch.cat(out).double(),torch.cat(top),err

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    Q=rm.embed(c['q'].cuda(),T[0],mu,False)
    G=rm.embed(c['g'].cuda(),T[1],mu,False)
    aq=dp.mass(Q,mu);ag=dp.mass(G,mu)
    all_text=torch.cat([T[0],T[1]],1)
    bank=(all_text,torch.nn.functional.pad(all_text,(0,0,0,33280-len(mu))).view(65,512,1024))
    G=G.double();G2=G.square()
    # Sources, labels and sample selection appear only in the diagnostic.
    s=r['s'];g=r['g'];y=g[s];has=np.bincount(s,minlength=len(g))>0
    source=np.stack([np.where(has&(g==j))[0] for j in range(25)])
    assert source.shape==(25,100)
    rng=np.random.default_rng(42)
    other=[np.where(~has&(g==j))[0] for j in range(25)]
    selected=np.stack([rng.choice(other[j],100,replace=False) for j in y])
    assert (g[selected]==y[:,None]).all()
    cand=np.concatenate([source[y],selected],1)
    u=np.stack([np.ones_like(y), (np.bincount(g)[y]-100)/100],1)
    dev='cuda';ids=torch.tensor(cand,dtype=torch.long,device=dev)
    w=torch.tensor(np.repeat(u,100,axis=1),dtype=torch.double,device=dev)
    labels=torch.tensor(y,device=dev);gl=torch.tensor(g,device=dev)
    src=torch.tensor(s,device=dev);den=torch.arange(1,len(g)+1,dtype=torch.double,device=dev)
    parts=[];err=0.;ties=0
    for l in range(0,len(Q),64):
        sl=slice(l,l+64);q=Q[sl].double();I=ids[sl];weight=w[sl]
        v=q@G.T
        r2=(q.square()@G2.T)/v.square()
        A=v.log()
        D=(1-r2).log()-ag.log()
        ok=labels[sl,None]==gl
        def prec(score):
            order=score.argsort(1,descending=True)
            hit=ok.gather(1,order);p=hit.cumsum(1)/den
            return p.scatter(1,order,p).gather(1,I)
        cost=(prec(v)-prec(2*A+D)).clamp_min(0)
        def bracket(value,t,only,w0):
            nonlocal ties
            negative,ix=value.masked_fill(~only,torch.inf).sort(dim=1,stable=True)
            x=value.gather(1,t)
            k=torch.searchsorted(negative,x.contiguous())
            good=(k>0)&(k<only.sum(1,keepdim=True))
            lo=(k-1).clamp_min(0);hi=k.clamp_max(negative.size(1)-1)
            right=negative.gather(1,hi);left=negative.gather(1,lo)
            ties+=int(((x==right)&good).sum())
            return good,ix.gather(1,lo),ix.gather(1,hi),torch.where(good,(x-left)/(right-left),0.),w0
        first=bracket(A,I,~ok,weight)
        S=I[:,:100];actual=src[sl,None]==S
        assert actual.sum(1).eq(1).all()
        tick=actual.long().argmax(1,keepdim=True)
        second=bracket(A.gather(1,S),tick,~actual,torch.ones_like(tick,dtype=torch.double))
        groups=[]
        for k,(mask,lo,hi,t,wt) in enumerate((first,second)):
            middle=I if k==0 else src[sl,None]
            if k==1:lo=S.gather(1,lo);hi=S.gather(1,hi)
            rows,pick=mask.nonzero(as_tuple=True)
            col=torch.stack([a[mask] for a in (middle,lo,hi)],1)
            rr=rows[:,None].expand_as(col)
            vals,lead,e=separation(q,G,rr.flatten(),col.flatten(),bank)
            err=max(err,e)
            values=torch.cat([vals.view(-1,3,4),D[rr,col,None]],2)
            a,b,h=values.unbind(1);f=t[mask][:,None]
            gap=a-((1-f)*b+f*h)
            common=lead.view(-1,3);same=(common==common[:,:1]).all(1)
            bad=gap[:,-1]<=0
            loss=cost[mask] if k==0 else torch.ones_like(same,dtype=torch.double)
            features=torch.cat([torch.ones_like(f),gap,a[:,:4],(gap>0).double()],1)
            levels=[]
            for use in (1.,bad,~bad,bad&same,bad*loss,same):
                tmp=features.new_zeros(len(q),features.size(1))
                tmp.index_add_(0,rows,features*(wt[mask]*use)[:,None])
                levels.append(tmp)
            groups.append(torch.stack(levels,1))
        parts.append(torch.stack(groups,1).cpu())
        if l%2048==0:print(l,ties,err,flush=True)
    x=torch.cat(parts).numpy()
    assert ties==0 and err<1e-5
    print((x[:,0].sum(0)[:,:6]/x[:,0].sum(0)[:,:1]),flush=True)
    np.savez_compressed(io.OUT/'event_names_precise.npz',x=x.astype('f4'),ties=ties,err=err,code=io.sha(__file__),
        ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),
        dp=io.sha(dp.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
