"""Exhaustive small-gallery checks on the exact Ext-1 bound implementation."""
from pathlib import Path
import ast,itertools
import numpy as np
import torch
p=Path(__file__).with_name('role_ceiling.py');tree=ast.parse(p.read_text(encoding='utf8'))
tree.body=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name=='bounds'];ns={'torch':torch}
exec(compile(tree,str(p),'exec'),ns);torch.set_num_threads(1);N=5
A=np.array(list(itertools.product(range(4),repeat=N)))
A=A[(A.min(1)<2)&(A.max(1)>=2)];Y=A>=2;F=A%2==1
V=ns['bounds'](torch.tensor(Y),torch.tensor(F)).numpy()
orders=np.array(list(itertools.permutations(range(N))));rank=orders.argsort(1)
for y,f,v in zip(Y,F,V):
    h=y[orders];aps=(h*h.cumsum(1)/np.arange(1,N+1)).sum(1)/y.sum()
    np.testing.assert_allclose(v[0],aps[0],atol=1e-12)
    for k in range(4):
        movable=np.where(y,f==k//2,f==k%2)
        preserve=np.ones(len(rank),bool);fixed=preserve.copy()
        for i,j in itertools.combinations(range(N),2):
            if movable[i] and movable[j] and y[i]!=y[j]:continue
            fixed&=rank[:,i]<rank[:,j]
            if not y[i] and y[j]:preserve&=rank[:,i]<rank[:,j]
        np.testing.assert_allclose(v[2+3*k],aps[fixed].max()-v[0],atol=1e-12)
        assert aps[preserve].max()-v[0]<=v[3+3*k]+1e-12
print(len(Y)*4,'restrictions x',len(rank),'orders OK')
