import math
import numpy as np
import torch
from scipy.special import gammaln,logsumexp
from cut import marginal,select

def fixture():
    x=torch.tensor([[4.,0.,-2.],[3.,1.,-2.],[-1.,3.,1.],[0.,4.,1.]],dtype=torch.float64)
    levels=[torch.arange(4),torch.tensor([0,0,1,1])]
    labels,info=select(levels,x)
    cuts=[[[0,1,2,3]],[[0,1],[2,3]],[[0],[1],[2,3]],[[0,1],[2],[3]],[[0],[1],[2],[3]]]
    values=[sum(float(gammaln(len(ids)))+marginal(x[ids].sum(0).numpy(),len(ids)) for ids in cut) for cut in cuts]
    vector=x.sum(0).numpy()
    direct=math.log(sum(math.exp(float(z)) for z in vector)/len(vector))
    mixture_error=abs(direct-marginal(vector,len(x)))
    map_error=abs(max(values)-info['log_map_weight']);evidence_error=abs(logsumexp(values)-info['log_sum_weight'])
    offset=torch.tensor([1.,-3.,.2,4.],dtype=torch.float64)
    shifted,other=select(levels,x+offset[:,None])
    assert torch.equal(labels,shifted)
    offset_error=abs(other['log_sum_weight']-info['log_sum_weight']-float(offset.sum()))
    assert max(mixture_error,map_error,evidence_error,offset_error)<1e-10
    return dict(mixture_error=mixture_error,map_error=map_error,evidence_error=float(evidence_error),offset_error=offset_error,enumerated_cuts=5)
