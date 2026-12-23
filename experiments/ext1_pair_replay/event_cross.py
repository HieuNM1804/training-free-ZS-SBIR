"""Explain the direction of AP changes at positive identities after ranking."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm,distinct_pair as dp

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3)
    r,c=nt.cached();T,mu=rm.bank(c)
    Q=rm.embed(c['q'].cuda(),T[0],mu,False)
    G=rm.embed(c['g'].cuda(),T[1],mu,False)
    aq=dp.mass(Q,mu);ag=dp.mass(G,mu)
    G=G.double();G2=G.square()
    g=torch.from_numpy(r['g']).long().cuda();s=torch.from_numpy(r['s']).long().cuda();y=g[s]
    den=torch.arange(1,len(g)+1,dtype=torch.double,device='cuda')
    rows=[];totals=[];ntie=0
    for l in range(0,len(Q),128):
        sl=slice(l,l+128);q=Q[sl].double()
        v=q@G.T
        r2=(q.square()@G2.T)/v.square()
        assert r2.max()<1
        score=2*(v.square()*(1-r2))/(aq[sl,None]*ag)
        # Labels enter only after both scores are fixed.
        pos=y[sl,None]==g
        n=pos.sum(1).double()
        row,col=pos.nonzero(as_tuple=True)
        def eval_order(a):
            order=a.argsort(1,descending=True)
            truth=pos.gather(1,order);cnt=truth.cumsum(1)
            precision=(cnt/den).scatter(1,order,cnt/den)
            count=(den-cnt).scatter(1,order,den-cnt)
            return precision[row,col],count[row,col]
        pre,f=eval_order(v);after,b=eval_order(score)
        A=v.log()
        D=(1-r2).log()-ag.log()
        negative,order=A.masked_fill(pos,torch.inf).sort(dim=1,stable=True)
        k=torch.searchsorted(negative,A.contiguous())[row,col]
        hi=(k==len(g)-n[row]);lo=(k==0)
        assert not (hi&lo).any()
        x=A[row,col];lft=(k-1).clamp_min(0)
        left=negative[row,lft];right=negative[row,k]
        ntie+=int((x==right).sum())
        t=(x-left)/(right-left)
        excess=D[row,col]-((1-t)*D[row,order[row,lft]]+t*D[row,order[row,k]])
        group=torch.where(hi,0,torch.where(lo,3,torch.where(excess>0,1,2)))
        fields=[torch.ones_like(x),pre,after,(f-b)/(len(g)-n[row]),(f>b).double(),(f<b).double()]
        values=torch.stack(fields,1)/n[row,None]
        block=torch.zeros(len(n)*4,len(fields),device='cuda',dtype=torch.double)
        block.index_add_(0,4*row+group,values)
        rows.append(block.view(len(n),4,-1).cpu())
        if l%2048==0:print(l,ntie,flush=True)
    out=torch.cat(rows).numpy()
    print(out.mean(0),flush=True)
    np.savez_compressed(io.OUT/'event_cross.npz',x=out,ties=ntie,code=io.sha(__file__),
        ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),
        dp=io.sha(dp.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
