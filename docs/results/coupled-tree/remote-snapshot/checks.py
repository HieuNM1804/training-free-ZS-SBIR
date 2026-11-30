import itertools
import numpy as np
import torch
from tree import build
from solver import solve,evidence

def fixture():
    x=torch.tensor([[4.,0.,-1.],[3.,0.,-1.],[0.,4.,-1.],[0.,3.,-1.]],dtype=torch.float64)
    y=x[[2,3,0,1]]+.1
    levels=[torch.tensor([0,0,1,1])]
    q=build(levels,x);g=build(levels,y)
    scores=evidence(q,g)
    possibilities=[float(scores[q['root'],g['root']])]
    possibilities.extend(float(sum(scores[i,p[i]] for i in range(2))) for p in itertools.permutations(range(2)))
    pairs,report=solve(q,g)
    error=abs(-report['objective']-max(possibilities));assert error<1e-9,error
    q2=build(levels,x+torch.tensor([1.,-2.,3.,.2])[:,None]);g2=build(levels,y-7.)
    offset=float(np.max(np.abs(evidence(q2,g2)-scores)));assert offset<1e-6
    assert report['relative_gap']<1e-8
    return dict(exhaustive_states=len(possibilities),objective_error=error,
        per_image_offset_error=offset,constraint_residual=report['constraint_residual'])
