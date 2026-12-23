"""Negative tail and AP of disjoint subsets under the original within-list order."""
import numpy as np,torch
from experiments.ext1_visual_error_audit import trajectory as tr, audit, capture as io

@torch.inference_mode()
def run():
    io.setup();Q,qs=tr.read('sketch','patch');G,gs=tr.read('photo','patch')
    g=G[22].cuda();_,labels,src=io.labels();labels=labels.numpy();src=src.numpy();y=labels[src]
    mat=torch.cat([(q.cuda()@g.T).cpu() for q in Q[22].split(64)])
    ranks=torch.cat([audit.order(z) for z in mat.split(64)]).numpy();mat=mat.numpy()
    rng=np.random.default_rng(42);rp=np.random.default_rng(43)
    saved=np.load(io.OUT/'disjoint.npz')['values'];out=np.zeros((len(y),2,2,2))
    for k in range(25):
        cls=rng.permutation(np.delete(np.arange(25),k));P=np.array_split(rp.permutation(np.flatnonzero(labels==k)),2)
        for i in np.flatnonzero(y==k):
            for b,c in enumerate(np.split(cls,2)):
                n=np.flatnonzero(np.isin(labels,c));neg=ranks[i,n];ix=np.argpartition(neg,99)[:100]
                tail=mat[i,n[ix]].mean(dtype=float);neg.sort()
                for a,pp in enumerate(P):
                    p=pp[pp!=src[i]];hits=np.searchsorted(neg,np.sort(ranks[i,p]))
                    assert hits.sum()==saved[i,a,b,0]
                    out[i,a,b]=tail,(hits/(hits+np.arange(1,len(p)+1))).mean()
    np.savez_compressed(io.OUT/'tail.npz',code=io.sha(__file__),inputs=io.sha(io.OUT/'disjoint.npz'),values=out)
    print('ok',flush=True)

if __name__=='__main__':run()
