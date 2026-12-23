"""Profile exact within-class assignments, including the weak-evidence limit."""
from .radial import io,torch,np
from . import native_ties as nt,refine_measure as rm

def pair_matrix(sim,loc):
    t=sim.gather(1,loc[:,None])-sim
    w=t[:,loc]
    return w+w.T

@torch.inference_mode()
def run():
    io.setup();torch.set_num_threads(3);r,c=nt.cached()
    T,m=rm.bank(c)
    X=c['q'].cuda();Y=c['g'].cuda()
    Q=rm.embed(X,T[0],m,False);G=rm.embed(Y,T[1],m,False)
    s=torch.from_numpy(r['s']).long().cuda();g=torch.from_numpy(r['g']).long().cuda()
    y=g[s];idx=s.unique()
    mu=m.double();mu=mu/mu.sum()
    rows=[];err=0.
    for j in range(25):
        ii=(y==j).nonzero().flatten();jj=idx[g[idx]==j]
        loc=torch.searchsorted(jj,s[ii]);n=loc.bincount()[loc].double()
        W=(loc[:,None]!=loc[None,:])/(9900*n[:,None]*n[None,:])
        assert abs(W.sum()-1)<1.e-12
        a=Q[ii].double();b=G[jj].double();v=a@b.T
        top=[];ids=[]
        for t in a.split(24):
            value,id0=(t[:,None,:]*b[None,:,:]).max(2)
            top.append(value);ids.append(id0)
        peak=torch.cat(top)/v;I=torch.cat(ids)
        four=I[:,loc];di=torch.diagonal(four)
        common=(di[:,None]==di[None,:])&(four==di[:,None])&(four.T==di[:,None])
        both=peak[:,loc]>.5;strong=common&both&both.T&both.diag()[:,None]&both.diag()[None,:]
        origin=X[ii].double()@Y[jj].double().T
        x=a.log()-.5*mu.log();h=b.log()-.5*mu.log()
        p0=(x-x.mean(1,keepdim=True))@(h-h.mean(1,keepdim=True)).T
        p1=((x-(x@mu)[:,None])*mu)@(h-(h@mu)[:,None]).T
        logits=v.log()
        delta=pair_matrix(logits,loc)
        check=pair_matrix(-peak.log(),loc)
        if common.any():err=max(err,float((delta-check)[common].abs().max()))
        # Any duplicate rows remain valid competitors. Keep exact and near ties as separate diagnostics.
        margins=torch.stack([pair_matrix(z,loc) for z in [origin,p0,p1,logits]])
        acc=0.5+0.5*margins.sign()
        groups=[]
        for mask in [~common,common&~strong,strong]:
            w=W*mask
            groups.append(torch.cat([w.sum().view(1),(acc*w).sum((1,2)),
                ((margins.abs()<1.e-11)*w).sum((1,2))]))
        rows.append(torch.stack(groups).cpu())
        if j%5==0:print(j,err,flush=True)
    assert err<1.e-10
    x=torch.stack(rows).numpy()
    print(x.mean(0)[:,:5],flush=True)
    np.savez_compressed(io.OUT/'code_dominance.npz',x=x,err=err,ref=io.sha(io.OUT/'native_support.npz'),
        nt=io.sha(nt.__file__),rm=io.sha(rm.__file__),code=io.sha(__file__),gpu=torch.cuda.get_device_name())
if __name__=='__main__':run()
