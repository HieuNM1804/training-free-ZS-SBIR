"""Two-sided local cosine control. Does not output retrieval scores."""
import torch, numpy as np
from experiments.ext1_visual_error_audit import capture as io, audit
from experiments.ext1_pair_replay.rank_diagnostic import contributions, concentration

@torch.inference_mode()
def run():
    io.setup()
    Q,q,eq,hq=contributions('sketch'); G,g,eg,hg=contributions('photo')
    _,lab,src=io.labels(); db=g.cuda(); y=lab[src].numpy(); gl=lab.numpy()
    rng=np.random.default_rng(48); t=np.zeros((2,25,3,10)); batch=[]
    def flush():
        u,p,hi,lo,dh,dl,valid,arm,w=np.concatenate(batch,axis=1)
        a=Q[torch.as_tensor(u,dtype=torch.long,device='cuda')]
        def metric(j):
            return concentration(a,G[torch.as_tensor(j,dtype=torch.long,device='cuda')]).cpu().numpy().astype(float)
        cp=metric(p);h=metric(hi)-cp;l=metric(lo)-cp
        alpha=np.divide(dl,dh+dl,out=np.full_like(dl,.5),where=(dh+dl)>0)
        v=alpha*h+(1-alpha)*l
        vals=np.stack([np.ones(len(u)),dh,dl,h,l,v,v>0,h>0,l>0,cp],1)
        for j,m in enumerate([np.ones(len(u)),valid,valid*(np.maximum(dh,dl)<=.001)]):
            np.add.at(t,(arm.astype(int),y[u.astype(int)],j),vals*(w*m)[:,None])
        batch.clear()
    for base in range(0,len(q),64):
        score=q[base:base+64].cuda()@db.T
        ranks=audit.order(score).numpy()
        for j,s in enumerate(score.cpu().numpy()):
            i=base+j; r=ranks[j]
            pos,neg=np.flatnonzero(gl==y[i]),np.flatnonzero(gl!=y[i]); neg=neg[np.argsort(r[neg])]
            before=np.searchsorted(r[neg],r[pos]); loss=before/(len(pos)*r[pos].astype(float))
            for arm in range(2):
                mass=1. if arm else loss.sum()
                if mass==0:continue
                sel=rng.choice(len(pos),128,p=None if arm else loss/mass)
                p=pos[sel]; ix=before[sel];valid=(ix>0)&(ix<len(neg))
                hi,lo=neg[(ix-1).clip(min=0)],neg[ix.clip(max=len(neg)-1)]
                dh=s[hi]-s[p];dl=s[p]-s[lo]
                # Rounded ties in the evaluator may differ by a float32 ulp in raw cosine.
                assert np.all((dh[valid]>=-2e-7)&(dl[valid]>=-2e-7))
                batch.append(np.stack([np.full(128,i),p,hi,lo,dh.clip(min=0),dl.clip(min=0),valid,np.full(128,arm),np.full(128,mass/128)]))
                if len(batch)==16:flush()
        if base%3200==0:print(base,flush=True)
    if batch:flush()
    assert np.isfinite(t).all()
    np.savez(io.OUT/'margin.npz',table=t,code=io.sha(__file__),helper=io.sha(io.ROOT/'experiments/ext1_pair_replay/rank_diagnostic.py'),q=hq,g=hg,err=[eq,eg])
    print('finished',t.sum(1)[:,:,0],flush=True)

if __name__=='__main__':run()
