"""Oracle group partitions with hidden cross-domain correspondence."""
import torch
from scipy.optimize import linear_sum_assignment

def group_mean(p,y,count):
    totals=p.new_zeros(count,p.shape[1]).index_add_(0,y.to(p.device),p)
    return totals/torch.bincount(y,minlength=count).to(p.device)[:,None]

def identify(q,g,ql,gl,count):
    qm=group_mean(q,ql,count);gm=group_mean(g,gl,count)
    permutation=torch.randperm(count,generator=torch.Generator().manual_seed(137))
    cost=qm@gm[permutation.to(g.device)].T
    row,column=linear_sum_assignment(cost.cpu().numpy(),maximize=True)
    assert (row==list(range(count))).all()
    assignments=dict(independent=permutation[cost.argmax(1).cpu()],
        hungarian=permutation[torch.tensor(column)],random=permutation)
    true=torch.arange(count);reports={}
    for name,a in assignments.items():
        reports[name]=dict(correct=int((a==true).sum()),groups=count,
            accuracy=float((a==true).float().mean()),assignment=a.tolist())
    return assignments,dict(permutation=permutation.tolist(),compatibility=cost.cpu().tolist(),reports=reports)
