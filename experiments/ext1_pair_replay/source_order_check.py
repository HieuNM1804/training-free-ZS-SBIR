"""Exhaustive small gallery check of the three-way AP loss partition."""
import ast
from itertools import combinations
from pathlib import Path
import numpy as np

def check():
    parsed=ast.parse(Path(__file__).with_name('source_order.py').read_text(encoding='utf8'))
    body=next(node for node in parsed.body if isinstance(node,ast.FunctionDef) and node.name=='measure')
    # The analytical toy has two designated source photos rather than 100.
    for c in ast.walk(body):
        if isinstance(c,ast.Constant) and c.value in (100,99):c.value-=98
    scope={'np':np};exec(compile(ast.Module(body=[body],type_ignores=[]),'measure.py','exec'),scope)
    count=0
    for n in range(3,9):
        for m in range(2,n):
            for pos in combinations(range(1,n+1),m):
                z=np.zeros((m,3))
                for t,s in enumerate(pos):
                    for p in pos:
                        for k in range(1,p):
                            if k in pos:continue
                            z[t,0 if p<=s else 1 if k<s else 2]+=1/(p*m)
                for candidate in combinations(range(m),2):
                    idx=np.isin(np.arange(m),candidate)
                    for a in candidate:
                        got=scope['measure'](np.array(pos),idx,a,n)
                        assert np.max(np.abs(got[6:9]-z[a]))<1e-13
                        assert np.max(np.abs(got[9:]-z[idx].mean(0)))<1e-13
                        assert abs(got[5]-sum((j+1)/h for j,h in enumerate(pos))/m)<1e-13
                        count+=1
    print(count,'direct partitions OK')
if __name__=='__main__':check()
