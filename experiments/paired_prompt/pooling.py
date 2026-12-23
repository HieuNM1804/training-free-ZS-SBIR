"""Controlled gallery aggregation. Only raw photo CLS defines neighbors."""
import torch as t
from torch.nn.functional import normalize
MODES=('Z','logpool','arithmetic','unit','perm')

def neighbors(g,k=20):
    rows=[]
    for i in range(0,len(g),512):
        m=g[i:i+512]@g.T
        m[:,i:i+len(m)].fill_diagonal_(-t.inf)
        rows.append(m.topk(k).indices)
    return t.cat(rows)

def pooled(g,idx):
    return t.cat([g[b].mean(1) for b in idx.split(256)])

@t.inference_mode()
def prepare(q,g,T,mode):
    assert mode in MODES
    Q=(100*(q@T[0].T)).softmax(1)
    embed=lambda x:(100*(x@T[1].T)).softmax(1)
    if mode=='Z':return Q,embed(g)
    idx=neighbors(g)
    if mode=='perm':
        idx=idx[t.randperm(len(g),generator=t.Generator().manual_seed(42))]
    if mode=='arithmetic':
        P=embed(g)
        return Q,t.cat([.5*(P[i:i+64]+P[idx[i:i+64]].mean(1)) for i in range(0,len(g),64)])
    consensus=.5*(g+pooled(g,idx))
    if mode=='unit':consensus=normalize(consensus)
    return Q,embed(consensus)
