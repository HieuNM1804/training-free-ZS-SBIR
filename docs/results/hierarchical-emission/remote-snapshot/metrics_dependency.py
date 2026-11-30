import itertools
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

def assess(matrix):
    n=len(matrix);positive=np.diag(matrix);negative=matrix[~np.eye(n,dtype=bool)]
    ranks=rankdata(np.concatenate([positive,negative]),method='average')[:n]
    auc=(ranks.sum()-n*(n+1)/2)/(n*len(negative))
    independent=((positive[:,None]>negative).mean()+.5*(positive[:,None]==negative).mean())
    assert abs(auc-independent)<1e-12
    _,assigned=linear_sum_assignment(matrix,maximize=True)
    row_wins=np.array([((matrix[i,i]>np.delete(matrix[i],i)).mean()+.5*(matrix[i,i]==np.delete(matrix[i],i)).mean()) for i in range(n)])
    return dict(global_auroc=float(auc),independent_auroc_error=float(abs(auc-independent)),row_pairwise_win=float(row_wins.mean()),row_top1_accuracy=float((matrix.argmax(1)==np.arange(n)).mean()),hungarian_accuracy=float((assigned==np.arange(n)).mean()),positive_diagonal=int((positive>0).sum()),diagonal_median=float(np.median(positive)),offdiagonal_median=float(np.median(negative))),assigned

def assignment_fixture():
    matrix=np.random.default_rng(137).normal(size=(5,5));r,c=linear_sum_assignment(matrix,maximize=True)
    exact=max(sum(matrix[i,j] for i,j in enumerate(p)) for p in itertools.permutations(range(5)))
    error=float(abs(matrix[r,c].sum()-exact));assert error<1e-12
    return dict(exhaustive_error=error,permutations=120)
