"""Analyze paired query interactions after scoring. No hybrid score ranks unseen photos."""

import torch

from tf_sbir.paired_domain_geometry import split_margins,win


NAMES = ("assignment","both","collide","reverse","one","valid_but_collide","margin",
         "abs_bias","margin_sq","bias_sq")
COLUMNS = ("old_both","new_margin","new_bias","new_both","gain","loss",
           "from_collision","from_reverse","from_positive_collision","from_negative_collision",
           "new_collision","assignment_gain","assignment_loss","to_positive_collision")


def summary(m,d):
    x,y = win(m+d),win(m-d)
    collide = x+y-2*x*y
    return torch.stack((win(m),x*y,collide,(1-x)*(1-y),x,collide*win(m),
                        m,d.abs(),m.square(),d.square()),-1)


def cross(u,v):
    # Only swap components for the two-by-two explanatory table, keeping their units.
    m,d = u
    n,e = v
    a,b,c,f = win(m+d),win(m-d),win(n+e),win(n-e)
    old,new = a*b,c*f
    change_m = win(n+d)*win(n-d)
    change_d = win(m+e)*win(m-e)
    collision = a+b-2*old
    after = c+f-2*new
    return torch.stack((old,change_m,change_d,new,new*(1-old),old*(1-new),
        new*collision,new*(1-a)*(1-b),new*collision*win(m),new*collision*(1-win(m)),
        old*after,win(n)*(1-win(m)),win(m)*(1-win(n)),old*after*win(n)),-1)


def marginal(score,diag,index,sl):
    left = diag[sl,None]-score[sl][:,index]
    right = diag[None]-score[:,index[sl]].T
    return split_margins(left,right)


def analyze(features,src,labels,edges,batch=128):
    n = len(src)
    device = src.device
    unique,index = torch.unique(src,return_inverse=True)
    scores = {name:q.double() @ g[unique].double().T for name,(q,g) in features.items()}
    own = {name:score.gather(1,index[:,None])[:,0] for name,score in scores.items()}
    counts = torch.zeros(n,2,device=device,dtype=torch.float64)
    results = {name:torch.empty((n,2,len(NAMES)),device=device,dtype=torch.float64) for name in features}
    results.update({a+"__"+b:torch.empty((n,2,len(COLUMNS)),device=device,dtype=torch.float64)
                    for a,b in edges})
    for first in range(0,n,batch):
        sl = slice(first,first+batch)
        same = labels[sl,None]==labels[None]
        different = src[sl,None]!=src[None]
        groups = torch.stack((same & different,~same & different),1).double()
        counts[sl] = groups.sum(-1)
        def collect(key,z):
            results[key][sl] = (groups @ z.double())/counts[sl,:,None]
        current = {}
        for key,score in scores.items():
            current[key] = marginal(score,own[key],index,sl)
            collect(key,summary(*current[key]))
        for x,y in edges:
            collect(x+"__"+y,cross(current[x],current[y]))
    return results,counts
