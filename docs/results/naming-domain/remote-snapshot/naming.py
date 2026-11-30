from collections import Counter
from pathlib import Path
import ast,itertools
import numpy as np
from scipy.optimize import linear_sum_assignment

def naming(top,groups):
    counts=[Counter(top[groups==i].flatten().tolist()) for i in range(int(groups.max())+1)]
    words=sorted({w for c in counts for w,_ in c.most_common(20)})
    lookup={w:i for i,w in enumerate(words)};weights=np.zeros((len(counts),len(words)),dtype=np.int64)
    assert len(words)>=len(counts)
    for i,c in enumerate(counts):
        for w,n in c.most_common(4):weights[i,lookup[w]]=n
    rows,cols=linear_sum_assignment(weights,maximize=True)
    assert np.array_equal(rows,np.arange(len(counts)))
    ids=[words[c] for c in cols]
    banks=dict(scd=ids,independent=sorted({c.most_common(1)[0][0] for c in counts}),
        top4=sorted({w for c in counts for w,_ in c.most_common(4)}))
    for i in range(min(8,len(counts))):
        direct={}
        for row in top[groups==i].tolist():
            for w in row:direct[w]=direct.get(w,0)+1
        assert direct==dict(counts[i])
    return banks,dict(groups=len(counts),candidates=words,assigned=ids,
        votes=weights[rows,cols].tolist(),zero_vote_assignments=int((weights[rows,cols]==0).sum()),
        objective=int(weights[rows,cols].sum()),count_enumeration_verified=True)

def verify():
    source=Path(__file__).with_name('author_utils.py').read_text()
    fn=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='assign_name')
    env=dict(np=np,linear_assignment=lambda x:np.stack(linear_sum_assignment(x),axis=1))
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'<archived-author-assign-name>','exec'),env)
    counters={0:Counter({0:5,1:3,2:1}),1:Counter({0:6,2:4,3:2}),2:Counter({2:6,3:4,4:1})}
    words=list(range(5));ind,w=env['assign_name'](words,counters,num_common=4)
    objective=int(w[ind[:,0],ind[:,1]].sum())
    exact=max(sum(w[i,c] for i,c in enumerate(cols)) for cols in itertools.permutations(range(5),3))
    r,c=linear_sum_assignment(w[:3],maximize=True)
    assert objective==exact==int(w[r,c].sum())
    return dict(author_function_objective=objective,exhaustive_objective=int(exact),
        rectangular_objective=int(w[r,c].sum()),author_function_executed=True)