"""Positive versus negative role attribution for held-fixed photo effects."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3)
    ref,c=nt.cached();T,mu=rm.bank(c)
    def features(v,t):
        z=rm.embed(v,t,mu,False);a=z.sum(1)
        return z/a[:,None],a
    Q,_=features(c['q'].cuda(),T[0])
    G,ag=features(c['g'].cuda(),T[1])
    g=torch.from_numpy(ref['g']).long().cuda()
    y=g[torch.from_numpy(ref['s']).long().cuda()]
    loga=ag.double().log()
    M=torch.stack([loga[g==k].mean() for k in range(25)])
    D=loga-M[g]
    den=torch.arange(1,len(g)+1,dtype=torch.double,device='cuda')
    rows=[];difficulty=[]
    for l in range(0,len(Q),128):
        sl=slice(l,l+128)
        v=(Q[sl]@G.T).double()
        pos=y[sl,None]==g
        scores=[]
        # P-only and N-only interventions use labels, after scoring.
        for m in (torch.zeros_like(D),M[g]):
            block=[]
            for dx in (0.,D*pos,D*~pos,D):
                order=(v*(m+dx).exp()).argsort(-1,descending=True)
                ok=g[order]==y[sl,None]
                block.append(((ok.cumsum(-1)/den)*ok).sum(-1)/ok.sum(-1))
            scores.append(torch.stack(block,1))
        rows.append(torch.stack(scores,1).cpu())
        # Strict outranking by negatives. Share any boundary ties in equal proportion.
        neg=v.masked_fill(pos,-torch.inf).sort(1).values.contiguous()
        count=len(g)-torch.searchsorted(neg,v.contiguous(),right=True)
        count=count.masked_fill(~pos,len(g)+1)
        half=pos.sum(1,keepdim=True).double()/2
        med=count.sort(1).values.gather(1,half.long())
        less=count<med;eq=count==med
        easy=less.double()+eq*(half-less.sum(1,keepdim=True))/eq.sum(1,keepdim=True)
        hard=pos.double()-easy
        assert easy.min()>=0 and hard.min()>=0
        for w in (easy,hard):
            torch.testing.assert_close(w.sum(1,keepdim=True),half)
        difficulty.append(torch.cat([((w*D).sum(1,keepdim=True)/half) for w in (easy,hard)],1).cpu())
        if l%4096==0:print(l,flush=True)
    x=torch.cat(rows).numpy();d=torch.cat(difficulty).numpy()
    print(x.mean(0),d.mean(0),flush=True)
    np.savez_compressed(io.OUT/'refine_side.npz',x=x,d=d,code=io.sha(__file__),
        ref=io.sha(io.OUT/'native_support.npz'),nt=io.sha(nt.__file__),
        rm=io.sha(rm.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
