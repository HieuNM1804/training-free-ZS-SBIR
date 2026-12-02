"""Retain per-query AP from the official function, changing only its return."""
import ast,copy,inspect,torch
from kd_eval import _retrieval_metrics

def per_query_metrics():
    tree=ast.parse(inspect.getsource(_retrieval_metrics))
    function=tree.body[0];assert isinstance(function.body[-1],ast.Return)
    original=copy.deepcopy(function.body[:-1])
    function.body[-1]=ast.parse('return ap, precision_at_k, map_k, p_k').body[0]
    assert all(ast.dump(a)==ast.dump(b) for a,b in zip(original,function.body[:-1]))
    ast.fix_missing_locations(tree)
    namespace=dict(_retrieval_metrics.__globals__)
    exec(compile(tree,'official_return_vectors','exec'),namespace)
    return namespace['_retrieval_metrics']

def describe(base,changed,ap0,ap1):
    delta=ap1-ap0;names=['redundancy','query_relevance','top8_overlap']
    summary={name:dict(baseline=float(base[:,i].mean()),method=float(changed[:,i].mean())) for i,name in enumerate(names)}
    bins=[]
    order=base[:,0].argsort()
    for indices in torch.tensor_split(order,4):
        bins.append(dict(queries=len(indices),redundancy_mean=float(base[indices,0].mean()),
            baseline_mAP=float(ap0[indices].mean()),method_mAP=float(ap1[indices].mean()),
            delta_mAP=float(delta[indices].mean())))
    return dict(text_statistics=summary,baseline_redundancy_quartiles=bins,
        improved_queries=int((delta>1e-6).sum()),degraded_queries=int((delta< -1e-6).sum()),
        unchanged_queries=int((delta.abs()<=1e-6).sum()),
        interpretation_limit='These are descriptive unseen diagnostics; correlation does not prove causation.')
