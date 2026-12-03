import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

N=49
row=np.repeat(np.arange(N),N);col=np.tile(np.arange(N),N)
constraints=coo_matrix((np.ones(2*N*N),(np.r_[row,N+col],np.r_[np.arange(N*N),np.arange(N*N)])),shape=(2*N,N*N)).tocsr()

def solve(cost,a,b):
    target=np.r_[a,b]
    answer=linprog(cost.ravel(),A_eq=constraints,b_eq=target,bounds=(0,None),method='highs',
                   options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
    assert answer.success,answer.message
    plan=answer.x.reshape(N,N);u=answer.eqlin.marginals[:N];v=answer.eqlin.marginals[N:]
    slack=cost-u[:,None]-v[None,:]
    errors=dict(marginal=float(np.max(np.abs(constraints@answer.x-target))),
                negativity=float(max(0.,-plan.min())),dual=float(max(0.,-slack.min())),
                gap=float(abs(answer.fun-a@u-b@v)),complementarity=float(np.max(np.abs(plan*slack))))
    assert max(errors.values())<1e-7,errors
    active=plan>0
    certificate=dict(rows=row[active.ravel()],cols=col[active.ravel()],mass=plan[active],u=u,v=v)
    independent=float(a@cost@b);assert answer.fun<=independent+1e-8
    return -float(answer.fun),-independent,certificate,errors
