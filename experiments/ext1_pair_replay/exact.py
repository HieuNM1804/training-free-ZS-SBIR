"""Inspect the frozen patch contributions at the failing ranks only."""
import numpy as np, torch
from experiments.ext1_visual_error_audit import trajectory as tr, capture as io, audit
from experiments.ext1_visual_error_audit.mvp import freeze

from experiments.ext1_pair_replay.rank_diagnostic import contributions, concentration

@torch.inference_mode()
def run():
    io.setup()
    Q,q,eq,hq=contributions('sketch')
    G,g,eg,hg=contributions('photo')
    names,lab,src=io.labels()
    db=g.cuda()
    def ranks(a):
        return np.concatenate([audit.order(x.cuda()@db.T).numpy() for x in a.split(64)])
    r=ranks(q);sources,ix=src.unique(return_inverse=True);pr=ranks(g[sources])
    y,gl=lab[src].numpy(),lab.numpy()
    peers=[np.where(ix.numpy()==s)[0] for s in range(len(sources))]
    rng=np.random.default_rng(46);k=128
    scores=np.concatenate([(x.cuda()@db.T).cpu().numpy() for x in q.split(64)])
    t=np.zeros((25,5,5,2,5));batch=[]
    rand=np.random.default_rng(146)
    others=[np.flatnonzero(gl[sources.numpy()]==c) for c in range(25)]
    def flush():
        u,p,n,h,cat,new,control,ctrl_n,w=np.concatenate(batch,axis=1)
        a=Q[torch.as_tensor(u,device='cuda',dtype=torch.long)]
        def spec(j):
            return concentration(a,G[torch.as_tensor(j,device='cuda',dtype=torch.long)]).cpu().numpy().astype(float)
        cp=spec(p);dn=spec(n)-cp;dh=spec(h)-cp
        i=u.astype(int);sp=scores[i,p.astype(int)]
        for k,(ids,z,group,ctrl) in enumerate([(n,dn,cat,ctrl_n),(h,dh,cat,ctrl_n),(h,dh,new,control),(h,dh,control,new),(n,dn,ctrl_n,cat)]):
            gap=scores[i,ids.astype(int)]-sp
            assert gap.min()>-2e-7
            v=np.stack([np.ones(len(u)),z,z>0,gap,cat!=new],1)
            for j,mask in enumerate([np.ones(len(u)),gap<=.001]):
                np.add.at(t,(y[i],k,group.astype(int),j),v*(mask*w)[:,None])
        batch.clear()
    for i,c in enumerate(y):
        pos,neg=np.flatnonzero(gl==c),np.flatnonzero(gl!=c)
        neg=neg[np.argsort(r[i,neg])];rp=r[i,pos].astype(float)
        before=np.searchsorted(r[i,neg],rp);w=before/(len(pos)*rp)
        if w.sum()==0:continue
        j=rng.choice(len(pos),size=k,p=w/w.sum())
        p,n=pos[j],neg[rng.integers(before[j])]
        s=ix[i].item();pool=peers[s][peers[s]!=i];own=pr[s,p]<pr[s,n]
        if len(pool):
            b=r[rng.choice(pool)];red=b[p]<b[n]
            cat=np.where(own,np.where(red,0,1),np.where(red,3,2))
        else:cat=np.full(k,4)
        m=np.full(k,-1);h=m.copy();cl=gl[neg]
        for label in np.unique(gl[n]):
            ii=np.flatnonzero(gl[n]==label);other=neg[cl==label]
            ind=np.searchsorted(r[i,other],r[i,p[ii]])
            assert min(ind)>0;h[ii]=other[ind-1];ok=ind<len(other);m[ii[ok]]=other[ind[ok]]
        assert np.all(gl[n]==gl[h]) and np.all(r[i,h]<r[i,p])
        alt=rand.choice(others[c][others[c]!=s])
        def group(other,opponent):
            if not len(pool):return np.full(k,4)
            ok=pr[other,p]<pr[other,opponent];rr=b[p]<b[opponent]
            return np.where(ok,np.where(rr,0,1),np.where(rr,3,2))
        new=group(s,h);control=group(alt,h);ctrl_n=group(alt,n)
        batch.append(np.stack([np.full(k,i),p,n,h,cat,new,control,ctrl_n,np.full(k,w.sum()/k)]))
        if len(batch)==16:flush()
    if batch:flush()
    assert np.isfinite(t).all()
    np.savez(io.OUT/'exact.npz',table=t,code=io.sha(__file__),helper=io.sha(io.ROOT/'experiments/ext1_pair_replay/rank_diagnostic.py'),q=hq,g=hg,err=[eq,eg])
    print(t.sum((0,2))[:,:,0],flush=True)

if __name__=='__main__':run()
