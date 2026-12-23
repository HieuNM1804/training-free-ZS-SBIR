"""Exhaustive near-inversion oracle for tied and non-tied toy rows."""
from itertools import permutations,product
import torch
from .coverage import lost

def check():
    s=torch.tensor(list(product([-.0004,0.,.0004],repeat=5)),dtype=torch.float32)
    truth=torch.tensor([1,0,0,1,0],dtype=torch.bool).expand_as(s)
    x=lost(s,truth,torch.zeros(len(s),dtype=torch.long))
    keys=(s+1)*.5
    ord0=keys.topk(5,dim=1).indices
    def ap(v):
        hit=truth.gather(1,v)
        return ((hit.cumsum(1).double()/torch.arange(1,6))*hit).sum(1)/2
    base=ap(ord0)
    assert torch.allclose(1-base,x[:,0,0],rtol=0,atol=1e-12)
    for j,eps in enumerate([.001,.0001]):
        best=base.clone()
        for perm in permutations(range(5)):
            ids=torch.tensor(perm).expand_as(s)
            rank=ids.argsort(1)
            eligible=torch.ones(len(s),dtype=torch.bool)
            for a,b in product([0,3],[1,2,4]):
                frozen=(2*keys[:,a].double()-2*keys[:,b].double()).abs()>eps
                compatible=(rank[:,a]<rank[:,b])==(keys[:,a]>keys[:,b])
                eligible&=(~frozen)|compatible
            best=torch.maximum(best,ap(ids)*eligible)
        assert (best-base-x[:,j,4]).abs().max()<1e-12
    print('486 oracle bounds with 120 permutations each OK')
if __name__=='__main__':check()
