import torch as t
from .pooling import neighbors,prepare
from .vote import matrix,votes
from experiments.ext1_pair_replay.radial import io
@t.inference_mode()
def audit():
    io.setup();t.set_num_threads(2)
    a=t.load(io.META/'native18.pt',map_location='cpu',mmap=True,weights_only=True)
    q,g,T=[a[k].cuda() for k in ('q','g','N')];Q,G=prepare(q,g,T,'Z');W=matrix(neighbors(g,256));_,label,s=io.labels();y=label[s]
    parts=[]
    for i in range(0,len(Q),64):
        sl=slice(i,i+64);b=Q[sl]@G.T;v=next(votes(b,W.T))/1.50001
        vals=[]
        for x in (b,v):
            r=(x.cpu()+1)*.5;u=r.topk(len(g),1).indices[:,:200];k=r.topk(200,1).indices
            assert t.equal(r.gather(1,k),r.gather(1,u))
            counts=[(label[j]==y[sl,None]).sum(1) for j in (k,u)]
            tied=((r==r.gather(1,k[:,199:])).sum(1)>1)
            assert not ((counts[0]!=counts[1])&~tied).any()
            vals.extend(counts+[tied.int()])
        parts.append(t.stack(vals,1))
    import numpy as np
    info=t.cat(parts).numpy()
    print(info.mean(0),flush=True)
    np.savez_compressed(io.OUT/'ties23.npz',info=info,cache=io.sha(io.META/'native18.pt'),code=io.sha(__file__))
if __name__=='__main__':audit()
