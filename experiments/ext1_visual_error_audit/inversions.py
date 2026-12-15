"""Tiled integer accounting of every AP inversion. No floating-point scores are changed."""
import torch
import triton
import triton.language as tl


@triton.jit
def _count(ranks, sources, classes, peers, out, start, N:tl.constexpr, G:tl.constexpr,
           C:tl.constexpr, P:tl.constexpr, STRIDE:tl.constexpr, B:tl.constexpr):
    i = tl.program_id(0)
    q = start+i//(P*C)
    rival = i%C
    own = tl.load(classes+q).to(tl.int32)
    pos = own*P+(i//C)%P
    if rival!=own:
        k = tl.arange(0,B)
        col = rival*P+k
        photo = (N+tl.load(sources+q).to(tl.int32))*G
        miss = tl.load(ranks+q*G+col,mask=k<P,other=32767)<tl.load(ranks+q*G+pos)
        also = tl.load(ranks+photo+col,mask=k<P,other=32767)<tl.load(ranks+photo+pos)
        n = tl.load(peers+q*STRIDE).to(tl.int32)
        times = tl.full((B,),0,tl.int32)
        for t in range(0,n):
            peer = tl.load(peers+q*STRIDE+1+t).to(tl.int32)*G
            prior = tl.load(ranks+peer+col,mask=k<P,other=32767)<tl.load(ranks+peer+pos)
            times += prior.to(tl.int32)
        tl.store(out+i*4,tl.sum(miss.to(tl.int32),0))
        tl.store(out+i*4+1,tl.sum((miss & also).to(tl.int32),0))
        tl.store(out+i*4+2,tl.sum(tl.where(miss,times,0),0))
        tl.store(out+i*4+3,tl.sum(tl.where(miss & also,times,0),0))


def counts(ranks,sources,classes,peers,start,batch,p,c):
    assert ranks.is_contiguous() and ranks.dtype==torch.int16
    assert ranks.shape[1]==p*c<32767 and p*peers.shape[1]<32767
    out = torch.zeros(batch,p,c,4,device="cuda",dtype=torch.int16)
    _count[(batch*p*c,)](ranks,sources,classes,peers,out,start,len(classes),p*c,c,p,peers.shape[1],
                         triton.next_power_of_2(p),num_warps=4)
    return out


def validate():
    """Cross-check GPU counts with exhaustive direct comparisons on a small table."""
    gen = torch.Generator().manual_seed(42)
    p,c = 7,3
    cls = torch.tensor([0,0,0,1,1,2],dtype=torch.int32)
    src = cls.clone()
    peer = torch.tensor([[2,1,2],[2,0,2],[2,0,1],[1,4,0],[1,3,0],[0,0,0]],dtype=torch.int32)
    r = torch.rand(len(cls)+c,p*c,generator=gen).argsort(1).short()
    x = torch.cat([counts(r.cuda(),src.cuda(),cls.cuda(),peer.cuda(),j,2,p,c).cpu() for j in (0,2,4)])
    ref = torch.zeros_like(x)
    for i,k in enumerate(cls):
        for j in range(p):
            inv = (r<r[:,k*p+j,None]).int().view(-1,c,p)
            inv[:,k] = 0
            bad,photo = inv[i],inv[len(cls)+src[i]]
            other = inv[peer[i,1:1+peer[i,0]].long()].sum(0)
            for m,z in enumerate((bad,bad*photo,bad*other,bad*other*photo)):
                ref[i,j,:,m] = z.sum(1)
    assert torch.equal(x,ref)
