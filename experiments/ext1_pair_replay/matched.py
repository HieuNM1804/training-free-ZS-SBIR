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
    t=np.zeros((25,5,3,8));batch=[]
    def flush():
        u,p,n,h,m,hi,lo,cat,w=np.concatenate(batch,axis=1)
        a=Q[torch.as_tensor(u,device='cuda',dtype=torch.long)]
        def spec(j):
            return concentration(a,G[torch.as_tensor(j,device='cuda',dtype=torch.long)]).cpu().numpy().astype(float)
        cp=spec(p); dn=spec(n)-cp
        def bracket(top,bot):
            i=u.astype(int);x=scores[i,p.astype(int)]
            dh=(scores[i,top.astype(int)]-x).clip(min=0); dl=(x-scores[i,bot.astype(int)]).clip(min=0)
            f=np.divide(dl,dh+dl,out=np.full_like(dl,.5),where=dh+dl>0)
            v=spec(top)-cp; r=spec(bot)-cp
            return v*f+r*(1-f),v,r,np.maximum(dh,dl)
        fixed,before,after,gap=bracket(h,m.clip(min=0));anyclass,*_=bracket(hi,lo)
        vals=np.stack([np.ones(len(u)),dn,fixed,before,after,anyclass,fixed>0,gap],1)
        for j,ok in enumerate([np.ones(len(u)),m>=0,(m>=0)&(gap<=.001)]):
            np.add.at(t,(y[u.astype(int)],cat.astype(int),j),vals*(ok*w)[:,None])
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
        batch.append(np.stack([np.full(k,i),p,n,h,m,neg[before[j]-1],neg[before[j].clip(max=len(neg)-1)],cat,np.full(k,w.sum()/k)]))
        if len(batch)==16:flush()
    if batch:flush()
    assert np.isfinite(t).all()
    np.savez(io.OUT/'matched.npz',table=t,code=io.sha(__file__),q=hq,g=hg,err=[eq,eg])
    print(t.sum((0,1))[:,0],flush=True)

if __name__=='__main__':run()
