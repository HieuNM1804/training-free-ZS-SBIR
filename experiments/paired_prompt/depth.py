import numpy as np
import torch as t
from experiments.ext1_pair_replay.radial import io,metric
from .pooling import prepare,neighbors

@t.inference_mode()
def audit():
    io.setup();t.set_num_threads(2);t.manual_seed(42)
    m=io.META/'native18.pt';f=t.load(m,map_location='cpu',mmap=True,weights_only=True)
    q,g,T=[f[k].cuda() for k in ('q','g','N')];idx=neighbors(g).cpu();perm=t.randperm(len(g),generator=t.Generator().manual_seed(42))
    _,label,s=io.labels();y=label[s];result=[];hi=0.;modes=['Z','arithmetic','unit','logpool','linear','random']
    for mode in modes:
        if mode in modes[:4]:
            Q,G=prepare(q,g,T,mode)
            score=t.cat([(b@G.T).cpu() for b in Q.split(64)]);del Q,G
        else:
            dest=idx if mode=='linear' else idx[perm]
            score=t.cat([.5*(b+b[:,dest].mean(2)) for b in z.split(32)])
            if mode=='linear':
                hi=(score-check).abs().max().item();assert hi<2e-6
        if mode=='Z':z=score
        if mode=='arithmetic':check=score
        rows=[];tops=[]
        for i,b in enumerate(score.split(64)):
            a=slice(64*i,64*i+len(b));order=((b+1)*.5).topk(len(g),1).indices
            hit=label[order].eq(y[a,None]);contrib=hit.cumsum(1)*hit/t.arange(1,len(g)+1)/hit.sum(1,True)
            top=t.zeros_like(hit).scatter_(1,order[:,:200],hit[:,:200]);tops.append(top)
            old=top if mode=='Z' else base[a]
            rows.append(t.stack([contrib[:,:200].sum(1),contrib[:,200:].sum(1),top.sum(1),(top&~old).sum(1),(~top&old).sum(1)],1))
        if mode=='Z':base=t.cat(tops)
        result.append(t.cat(rows).numpy());print(mode,result[-1].mean(0,dtype=float),flush=True);del tops,score
    np.savez_compressed(io.OUT/'goal23_depth.npz',modes=modes,info=result,high=hi,code=io.sha(__file__),cache=io.sha(m),seed=42)
if __name__=='__main__':audit()
