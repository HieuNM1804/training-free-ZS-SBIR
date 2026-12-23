"""Frozen word-omission probe. No retrieval system is chosen or modified."""
from .radial import io,torch as t,np
from . import native_ties as nt,refine_measure as rm

@t.inference_mode()
def run():
    io.setup();t.set_num_threads(3);r,c=nt.cached();T,mu=rm.bank(c)
    x=[c[k].cuda() for k in ('q','g')];rng=np.random.default_rng(42)
    ids=np.r_[rng.permutation(601)%8,rng.permutation(32520)%8]
    panel=t.as_tensor(ids,device='cuda')
    word=[rm.embed(z,v,mu,True).argmax(1) for z,v in zip(x,T)]
    g=t.as_tensor(r['g'],device='cuda').long();s=t.as_tensor(r['s'],device='cuda').long()
    y=g[s];i=t.arange(len(y),device='cuda');j=t.arange(len(g),device='cuda')
    assert (len(i),len(j))==(14179,17100)
    sums=[];totals=[];count=t.bincount(s,minlength=len(g));valid=count>0
    assert t.all(g[valid].bincount()==100)
    mult=count[s].double().reciprocal();assert abs(float(mult.sum())-2500)<1e-7
    for h,(a,V) in enumerate(zip(x,T)):
        val=t.full((len(i),3,2),float('nan'),device='cuda',dtype=t.float64)
        pair=t.full_like(val,float('nan'));wt=mult if h==0 else valid.double()
        for k in range(8):
            use=panel!=k;out=t.where(~use)[0];bank=V[use]
            p=rm.embed(a,bank,mu[use],True);assert t.isfinite(p).all()
            cand=[p@bank,bank[p.argmax(1)],a];del p
            scores=t.stack([V[out]@z.T for z in cand],1)
            target=word[1][s] if h==0 else word[0]
            rows=i[panel[target]==k];assert t.isfinite(scores).all()
            for part in rows.split(128):
                if not len(part):continue
                loc=t.searchsorted(out,target[part]);assert t.equal(out[loc],target[part])
                chosen=part if h==0 else s[part];v=scores[loc]
                true=v.gather(2,chosen[:,None,None].expand(-1,3,1))
                win=(true>v).float()+.5*(true==v)
                same=y[part,None]==(y if h==0 else g)
                diff=s[part,None]!=(s if h==0 else j)
                for b,m in enumerate((~same,same&diff)):
                    assert m.sum(1).min()>0
                    val[part,:,b]=(win*m[:,None]).sum(2).double()/m.sum(1)[:,None]
                    weights=m*wt[None];den=weights.sum(1)
                    assert (den-(2400 if b==0 else 99)).abs().max()<1e-7
                    pair[part,:,b]=(win*weights[:,None]).sum(2)/den[:,None]
            del scores
        assert t.isfinite(val).all()
        assert t.isfinite(pair).all()
        totals.append(t.stack([t.stack([z[y==k].sum(0) for k in range(25)]) for z in [pair,val*mult[:,None,None],pair*mult[:,None,None]]]).cpu().numpy())
        sums.append(t.stack([val[y==z].sum(0) for z in range(25)]).cpu().numpy());print(h,val.mean(0),flush=True)
    np.savez_compressed(io.OUT/'role_balancedwords.npz',totals=totals,sums=sums,n=y.bincount().cpu().numpy(),ids=ids,code=io.sha(__file__),rm=io.sha(rm.__file__),ref=io.sha(io.OUT/'native_support.npz'),gpu=t.cuda.get_device_name())
if __name__=='__main__':run()
