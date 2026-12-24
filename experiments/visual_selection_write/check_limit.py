from pathlib import Path
import torch as t,tarfile,ast,json,hashlib
from paths import split_weights
D=Path('ket-qua/anh-anh/P116b');old=D.with_name('P116');res={}
with tarfile.open(D/'visual.tgz') as f,tarfile.open(old/'visual.tgz') as g:
 changed=[p for p in f.getnames() if f.extractfile(p).read()!=g.extractfile(p).read()];print('changed',changed);assert all(k.endswith(('worker.py','lock92.json')) for k in changed)
 keys=[tuple(next(ast.literal_eval(i.value) for i in ast.parse(f.extractfile(k).read()).body if isinstance(i,ast.Assign) and i.targets[0].id=='MODES')) for k in f.getnames() if k.endswith(('diagnostics.py','worker.py','path_pairs.py'))];assert len(set(keys))==1 and len(keys)==3
for n in range(1,49):
 l=t.tensor([1.]*n+[0.]*(49-n),dtype=t.float64)
 a,r=split_weights(l);t.testing.assert_close(a-r,t.full_like(a,1/49))
print('two-level logits, all 48 counts: exact uniform')
t.manual_seed(42);x=t.randn(64,49,dtype=t.float64);x=x-x.mean(-1,True)
for beta in (.1,.01,.001,.0001):
 a,r=split_weights(beta*x);m=(a-r-1/49).norm(dim=-1);res[str(beta)]=[float(m.mean()),float((m/(a-1/49).norm(dim=-1)).mean())]
assert all(.009<res[str(b)][0]/res[str(10*b)][0]<.011 for b in [.01,.001,.0001]);print('synthetic',res)
(D/'limit.json').write_text(json.dumps(dict(two_level_cases=48,gaussian_seed=42,simulation=res,changed=changed),indent=2))
