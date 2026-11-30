from pathlib import Path
import ast
import numpy as np
import scipy.sparse as sp
import torch
from graph import graph,propagate

def verify():
    rng=torch.Generator().manual_seed(137)
    x=torch.nn.functional.normalize(torch.rand((16,12),generator=rng),dim=1).cuda()
    bank=torch.nn.functional.normalize(torch.rand((7,12),generator=rng),dim=1).cuda()
    S,meta,knn,sim=graph(x,[bank],torch.zeros(16,dtype=torch.long,device='cuda'))
    source=Path(__file__).with_name('author_utils.py').read_text();tree=ast.parse(source)
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('normalize_connection_graph','knn2laplacian')]
    env=dict(np=np,cp=np,csr_matrix=sp.csr_matrix,diags=sp.diags,eye=sp.eye)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<archived-author-graph>','exec'),env)
    kk=np.concatenate((np.full((7,10),-1),knn.cpu().numpy()))
    vv=np.concatenate((np.zeros((7,10)),sim.cpu().numpy()))
    L=env['knn2laplacian'](kk,vv,alpha=.3).toarray()
    local=np.eye(len(L))-.3*S.to_dense().cpu().numpy()
    graph_error=float(abs(L-local).max());assert graph_error<2e-7
    Y=np.zeros((23,7));Y[:7]=np.eye(7)
    exact=np.linalg.solve(L,Y)[7:];exact=exact/exact.sum(1,keepdims=True)
    actual,check=propagate(S,7,7)
    error=float(abs(exact-actual.cpu().numpy()).max());assert error<2e-6
    return dict(author_graph_max_error=graph_error,dense_solution_max_error=error,solver=check,author_graph_functions_executed=True)