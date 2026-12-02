"""Use the official KD-SBIR metric body on already computed cosine-scale scores."""
import ast, copy, inspect
from kd_eval import _retrieval_metrics


def score_metrics():
    tree=ast.parse(inspect.getsource(_retrieval_metrics));f=tree.body[0]
    loop=next(n for n in f.body if isinstance(n,ast.For))
    assignment=loop.body[0]
    assert isinstance(assignment,ast.Assign) and assignment.targets[0].id=='cosine'
    assert isinstance(assignment.value,ast.Call) and assignment.value.func.attr=='cpu'
    assert assignment.value.func.value.func.attr=='cosine_similarity'
    original=copy.deepcopy(loop.body[1:])
    loop.body[0]=ast.parse('cosine = query_feature.cpu()').body[0]
    assert all(ast.dump(a)==ast.dump(b) for a,b in zip(original,loop.body[1:]))
    assert isinstance(f.body[-1],ast.Return)
    f.body[-1]=ast.parse('return ap, precision_at_k, map_k, p_k').body[0]
    ast.fix_missing_locations(tree);ns=dict(_retrieval_metrics.__globals__)
    exec(compile(tree,'official_metrics_precomputed_scores','exec'),ns)
    return ns['_retrieval_metrics']
