import itertools
import numpy as np
import torch
from scipy.special import logsumexp
from tree import build,independent

def evidence(tree,selected):
    return sum(float(logsumexp(tree['nodes'][i]['vector'])-np.log(len(tree['nodes'][i]['vector']))) for i in selected)

def fixture():
    levels=[torch.arange(3),torch.tensor([0,0,1])]
    logits=torch.tensor([[4.,1.,0.,-1.],[3.,0.,1.,-1.],[-1.,0.,1.,4.]])
    tree=build(levels,logits,budget=3)
    def cuts(i):
        children=tree['nodes'][i]['children'];out=[[i]]
        if children:
            for combination in itertools.product(*(cuts(j) for j in children)):
                out.append([v for part in combination for v in part])
        return out
    options=cuts(tree['root']);labels,chosen=independent(tree)
    error=abs(evidence(tree,chosen)-max(evidence(tree,c) for c in options));assert error<1e-12
    return dict(exhaustive_cuts=len(options),objective_error=error)

def infer(levels,logits,reference):
    coarse=build(levels,logits,budget=128);c,cn=independent(coarse)
    assert torch.equal(c,reference)
    fine=build(levels,logits,budget=int(levels[0].max())+1);f,fn=independent(fine)
    improvement=evidence(fine,fn)-evidence(coarse,cn);assert improvement>=-1e-6,improvement
    return f,fine['atoms'],dict(coarse_groups=int(c.max())+1,fine_groups=int(f.max())+1,
        atoms=fine['count'],objective_gain=improvement,coarse_replay_exact=True)

def purity(labels,groups):
    majority=0
    for i in range(int(groups.max())+1):majority+=int(torch.bincount(labels[groups==i]).max())
    return majority/len(labels)