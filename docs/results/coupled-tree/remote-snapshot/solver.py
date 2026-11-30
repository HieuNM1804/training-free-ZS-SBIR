import time
import numpy as np
import scipy.sparse as sp
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.special import logsumexp

def evidence(q,g,permutation=None):
    a=np.stack([n['vector'] for n in q['nodes']]);b=np.stack([n['vector'] for n in g['nodes']])
    if permutation is not None:b=b[:,permutation]
    result=np.empty((len(a),len(b)))
    for i,row in enumerate(a):result[i]=logsumexp(row[None,:]+b,axis=1)-np.log(a.shape[1])
    return result

def solve(q,g,permutation=None):
    started=time.time();score=evidence(q,g,permutation);n,m=score.shape
    rows=[];cols=[]
    for i,node in enumerate(q['nodes']):
        for atom in node['atoms']:
            rows.extend([int(atom)]*m);cols.extend((i*m+np.arange(m)).tolist())
    for j,node in enumerate(g['nodes']):
        for atom in node['atoms']:
            rows.extend([q['count']+int(atom)]*n);cols.extend((np.arange(n)*m+j).tolist())
    matrix=sp.csc_matrix((np.ones(len(rows)),(rows,cols)),shape=(q['count']+g['count'],n*m))
    result=milp(-score.ravel(),integrality=np.ones(n*m),bounds=Bounds(0,1),
        constraints=LinearConstraint(matrix,1,1),options=dict(time_limit=120,mip_rel_gap=1e-4))
    if result.x is None:raise RuntimeError('No feasible discrete incumbent: '+str(result.message))
    chosen=(result.x>.5).astype(float)
    residual=float(np.max(np.abs(matrix@chosen-1)))
    integrality=float(np.max(np.abs(result.x-chosen)))
    assert residual<1e-8 and integrality<1e-5,(residual,integrality)
    pairs=np.column_stack(np.unravel_index(np.flatnonzero(chosen),score.shape))
    objective=float(-(score.ravel()*chosen).sum())
    assert abs(objective-result.fun)<1e-5
    return pairs,dict(status=int(result.status),message=str(result.message),objective=objective,
        lower_bound=float(result.mip_dual_bound),relative_gap=float(result.mip_gap),
        constraint_residual=residual,integrality_error=integrality,nodes=int(result.mip_node_count),
        variables=n*m,constraints=matrix.shape[0],pairs=len(pairs),seconds=time.time()-started)
