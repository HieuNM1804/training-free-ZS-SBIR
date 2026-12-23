"""Disjoint positives and negatives. No alternate ranking or learned model."""
import numpy as np,torch
from experiments.ext1_visual_error_audit import trajectory as tr, audit, capture as io

@torch.inference_mode()
def run():
    io.setup();Q,qs=tr.read('sketch','patch');G,gs=tr.read('photo','patch')
    g=G[22].cuda();_,labels,src=io.labels();labels=labels.numpy();src=src.numpy();y=labels[src]
    mat=torch.cat([(q.cuda()@g.T).cpu() for q in Q[22].split(64)])
    ranks=torch.cat([audit.order(z) for z in mat.split(64)]).numpy();mat=mat.numpy()
    rng=np.random.default_rng(42);rp=np.random.default_rng(43)
    out=np.zeros((len(y),2,2,6));counts=np.zeros(len(y),np.int64)
    for k in range(25):
        cls=rng.permutation(np.delete(np.arange(25),k));P=np.array_split(rp.permutation(np.flatnonzero(labels==k)),2)
        N=[np.flatnonzero(np.isin(labels,u)) for u in np.split(cls,2)]
        assert len(np.unique(np.concatenate(P+N)))==17100
        for i in np.flatnonzero(y==k):
            for b,n in enumerate(N):
                neg=np.sort(ranks[i,n]);ns=mat[i,n].mean(dtype=float)
                counts[i]+=np.searchsorted(neg,ranks[i,src[i]])
                for a,pp in enumerate(P):
                    p=pp[pp!=src[i]]
                    cnt=np.searchsorted(neg,ranks[i,p]).sum();counts[i]+=cnt
                    out[i,a,b]=cnt,mat[i,p].mean(dtype=float),ns,len(p),len(n),np.searchsorted(neg,ranks[i,src[i]])
        if k%6==0:print(k,flush=True)
    np.savez_compressed(io.OUT/'disjoint.npz',code=io.sha(__file__),sketch=qs['sha256'],photo=gs['sha256'],values=out,counts=counts)

if __name__=='__main__':run()
