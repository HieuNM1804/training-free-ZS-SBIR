"""Post-score crossover at fixed total mass and conditional tail assignments."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm

def pairs(g,W,N,H):
    group=(g.astype(np.int64)*601+W)*32875+N
    perm=np.random.default_rng(42).permutation(len(g))
    order=perm[np.lexsort((H[perm],group[perm]))]
    out=[]
    for ix in np.split(order,np.flatnonzero(np.diff(group[order]))+1):
        size=len(ix)//2
        if not size:continue
        for offset in range(1+len(ix)%2):
            u=ix[offset:offset+size*2].reshape(-1,2)
            out.append(np.c_[u,np.full(size,1/(1+len(ix)%2))])
    a=np.concatenate(out);ij=a[:,:2].astype(int)
    mask=abs(H[ij[:,0]]-H[ij[:,1]])<.01
    return ij[mask],a[mask,2]

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    Q=rm.embed(c['q'].cuda(),T[0],mu,False)
    G=rm.embed(c['g'].cuda(),T[1],mu,False)
    scale=np.load(io.OUT/'refine_scale.npz')
    assert scale['ref']==io.sha(io.OUT/'native_support.npz')
    g=r['g'];idx,wt=pairs(g,r['Wgt'],r['Ngt'],scale['H'])
    assert len(wt)==8111 and sum(wt)==5287
    ids=torch.from_numpy(idx).long().cuda()
    g=torch.from_numpy(g).long().cuda();y=g[torch.from_numpy(r['s']).long().cuda()]
    W=torch.from_numpy(r['Wgt']).long().cuda();Tq=torch.from_numpy(r['Wqt']).long().cuda()
    a=G[:,:601].double()
    mass=a.sum(1,keepdim=True)
    peak=a.gather(1,W[:,None])
    assert (peak-a.max(1,keepdim=True).values).abs().max()<1.e-6
    tail=a.scatter(1,W[:,None],0.)
    dist=tail/tail.sum(1,keepdim=True)
    p=peak/mass
    assert torch.isfinite(dist).all()
    lower=p[ids[:,0],0]<=p[ids[:,1],0]
    left=torch.where(lower,ids[:,0],ids[:,1]);right=torch.where(lower,ids[:,1],ids[:,0])
    assert (W[left]==W[right]).all() and (g[left]==g[right]).all()
    topok=[];counts=[];err=0.
    for l in range(0,len(left),160):
        sl=slice(l,l+160);i=left[sl];j=right[sl];target=g[i]
        def change(u,v):
            new=dist[u]*(1-p[v])
            return mass[u]*new.scatter(1,W[u,None],p[v])
        A=change(i,j);B=change(j,i)
        topok.append(((A.argmax(1)==W[i])&(B.argmax(1)==W[j])).cpu())
        torch.testing.assert_close(A.sum(1),mass[i,0])
        torch.testing.assert_close(B.sum(1),mass[j,0])
        # In the two comparisons the 32,520 remaining terms are identical.
        diff=G[i].double()-G[j].double()
        def mul(z):
            return torch.cat([t.double()@z.T for t in Q.split(1024)])
        old=mul(diff)
        new=old+Q[:,:601].double()@(A-B-diff[:,:601]).T
        if l==0:
            alt=diff.clone();alt[:,:601]=A-B
            err=float((mul(alt)-new).abs().max());assert err<1.e-11
        good=y[:,None]==target;equal=Tq[:,None]==W[i]
        # Positive sign counts the less concentrated photo as the worse candidate.
        def signs(v):return torch.where(good,-v.sign(),v.sign()).long()
        pos,swap=signs(old),signs(new)
        table=[]
        for mask in (good&~equal,good&equal,~good&~equal,~good&equal):
            table.append(torch.stack([mask.sum(0),(pos*mask).sum(0),(swap*mask).sum(0)],1))
        counts.append(torch.stack(table,1).cpu())
        if l%1600==0:print(l,flush=True)
    ok=torch.cat(topok).numpy();print('stable',ok.mean(),'error',err,flush=True)
    np.savez_compressed(io.OUT/'refine_swap.npz',idx=idx,weight=wt,lower=lower.cpu().numpy(),
        stable=ok,cnt=torch.cat(counts).numpy().astype('i2'),peak=p[:,0].cpu().numpy(),err=err,
        scale=io.sha(io.OUT/'refine_scale.npz'),code=io.sha(__file__),ref=io.sha(io.OUT/'native_support.npz'),
        nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
