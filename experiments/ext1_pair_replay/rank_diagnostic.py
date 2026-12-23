"""Inspect the frozen patch contributions at the failing ranks only."""
import numpy as np, torch
from experiments.ext1_visual_error_audit import trajectory as tr, capture as io, audit
from experiments.ext1_visual_error_audit.mvp import freeze

@torch.inference_mode()
def contributions(role):
    vals,old,op,log=freeze.cached(role)
    parts=[];err=0.
    for i,v in enumerate(vals.split(64)):
        sl=slice(64*i,64*i+len(v))
        a=old['attention'][sl].cuda()
        z=(v.cuda()*a[...,None]).transpose(1,2).flatten(2)
        h=freeze.linear(z,op)
        diff=torch.nn.functional.normalize(h.sum(1),dim=1).cpu()-old['visual'][sl]
        err=max(err,diff.abs().max().item())
        parts.append(h)
    print(role,err,flush=True)
    assert err<1e-5
    return torch.cat(parts),old['visual'],err,log['input']

def concentration(a,b):
    cross=a@b.transpose(1,2)
    gram=cross@cross.transpose(1,2)
    return gram.square().sum((1,2))/gram.diagonal(dim1=1,dim2=2).sum(1).square()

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
    t=np.zeros((25,5,7));batch=[]
    def flush():
        u,p,n,m,cat,w=np.concatenate(batch,axis=1)
        a,pv,nv,mv=[v[torch.as_tensor(j,device='cuda',dtype=torch.long)] for v,j in [(Q,u),(G,p),(G,n),(G,m.clip(min=0))]]
        cp,cn,cm=[concentration(a,b).cpu().numpy() for b in (pv,nv,mv)]
        valid=m>=0
        val=np.stack([np.ones(len(u)),cp,cn,valid,cn*valid,cm*valid,(cn>cp)],1)
        np.add.at(t,(y[u.astype(int)],cat.astype(int)),val*w[:,None]);batch.clear()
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
        m=np.full(k,-1);cl=gl[neg]
        for label in np.unique(gl[n]):
            ii=np.flatnonzero(gl[n]==label);other=neg[cl==label]
            ind=np.searchsorted(r[i,other],r[i,p[ii]])
            ok=ind<len(other);m[ii[ok]]=other[ind[ok]]
        batch.append(np.stack([np.full(k,i),p,n,m,cat,np.full(k,w.sum()/k)]))
        if len(batch)==16:flush()
    if batch:flush()
    assert np.isfinite(t).all()
    np.savez(io.OUT/'rank-diagnostic.npz',table=t,code=io.sha(__file__),q=hq,g=hg,err=[eq,eg])
    print(t.sum(0),flush=True)

if __name__=='__main__':run()
