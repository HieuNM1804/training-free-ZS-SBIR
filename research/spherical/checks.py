import math
import numpy as np
import torch
from scipy.integrate import quad
from scipy.special import gammaln,logsumexp
from cut import logc,marginal,select

def fixture():
    errors=[]
    for k in (.01,1.,10.,100.):
        expected=math.log(k)-math.log(4*math.pi)-math.log(math.sinh(k))
        errors.append(abs(logc(k,3)-expected))
    vector=np.array([.4,.2,1.]);k=2.;length=np.linalg.norm(vector)
    integral=quad(lambda t:math.exp(k*length*t),-1,1,epsabs=1e-12)[0]/2
    integration_error=abs(marginal(vector,2,k)-(2*logc(k,3)+math.log(integral)))
    x=torch.tensor([[1.,0,0],[.99,.1,0],[0,1.,0],[.1,.99,0]],dtype=torch.float64)
    x=x/x.norm(dim=1,keepdim=True)
    levels=[torch.arange(4),torch.tensor([0,0,1,1])]
    labels,info=select(levels,x)
    cuts=[[[0,1,2,3]],[[0,1],[2,3]],[[0],[1],[2,3]],[[0,1],[2],[3]],[[0],[1],[2],[3]]]
    values=[sum(float(gammaln(len(ids)))+marginal(x[ids].sum(0).numpy(),len(ids)) for ids in cut) for cut in cuts]
    map_error=abs(max(values)-info['log_map_weight']);evidence_error=abs(logsumexp(values)-info['log_sum_weight'])
    assert max(errors+[integration_error,map_error,evidence_error])<1e-10
    return dict(normalizer_max_error=max(errors),sphere_integral_error=integration_error,
        map_error=map_error,evidence_error=float(evidence_error),enumerated_cuts=5)
