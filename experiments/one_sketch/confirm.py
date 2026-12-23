from pathlib import Path
import json, hashlib, numpy as np
from .paired_stats import summarize

root=Path('docs/results/one-sketch')
p=root/'sq_go03'
for f,h in json.loads((root/'p03-hashes.json').read_text()).items():
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h, f
summarize(p)
with np.load(p/'paired.npz') as r, np.load(Path('../stroke-gap-probe')/root/'sq_go02/paired.npz') as r0:
    assert len(set(r['sketches']))==500 and set(r['sketches']).isdisjoint(r0['sketches'])
    modes=list(r['modes']); y=r['class_ids']; names=r['classes']
    assert np.array_equal(np.bincount(y),np.full(25,20))
    i=modes.index('mix_border'); rows=[]
    draws=np.random.default_rng(42).integers(25,size=(10000,25))
    for control in ['Z','mix_scatter','mix_shift','mix_mirror']:
        j=modes.index(control)
        delta=(r['ap_all'][:,i].astype(float)-r['ap_all'][:,j])*100
        net=r['hits200'][:,i].astype(float)-r['hits200'][:,j]
        byclass=np.array([delta[y==k].mean() for k in range(25)])
        lo,hi=np.quantile(byclass[draws].mean(1),[.025,.975])
        rows.append(dict(control=control,delta_pp=delta.mean(),lo95=lo,hi95=hi,delta_hits200=net.mean(),classes_up=int((byclass>0).sum()),queries_up=int((delta>0).sum()),passed=bool(lo>0 and net.mean()>0)))
    result=dict(verified_disjoint=True,all_pass=all(d['passed'] for d in rows),contrasts=rows)
    print(result)
    (p/'confirmation.json').write_text(json.dumps(result,indent=2),encoding='utf8')
