from pathlib import Path as P
import hashlib,json,numpy as np
from .paired_stats import summarize
root=P('docs/results/one-sketch');q=root/'sq_go04'
for f,h in json.loads((root/'pre.json').read_text()).items():assert hashlib.sha256(P(f).read_bytes()).hexdigest()==h
summarize(q)
r=np.load(q/'paired.npz');r0=np.load(P('../ink-locality-check')/root/'sq_go03/paired.npz');assert np.array_equal(r['sketches'],r0['sketches'])
m=list(r['modes']);y=r['class_ids'];x=r['ap_all'].astype(float);h=r['hits200'].astype(float)
changes=json.loads((q/'entered_left.json').read_text());assert len(changes)==len(y)==500
for j,k in enumerate(['entered200','left200']):assert np.array_equal([len(v[j]) for v in changes],r[k][:,m.index('query')])
error={}
for a,b in [('Z','Z'),('query','mix_mirror')]:
 error[a]={k:float(abs(r[k][:,m.index(a)]-r0[k][:,list(r0['modes']).index(b)]).max()) for k in ['ap_all','hits200','ap200','p100']}
draws=np.random.default_rng(42).integers(25,size=(10000,25));results={}
for control in ['sym','query','worst','Z']:
 i,j=m.index('best'),m.index(control);d=100*(x[:,i]-x[:,j]);g=h[:,i]-h[:,j];lo,hi=np.quantile(np.array([d[y==k].mean() for k in range(25)])[draws].mean(1),[.025,.975]);results[control]=[d.mean(),lo,hi,g.mean()]
passes=all(results[c][0]>0 and results[c][3]>0 for c in ['sym','query','worst']) and results['sym'][1]>0
record=dict(restart_metrics=error,fields=['delta_pp','lo95','hi95','net_hits200'],contrasts=results,passed=bool(passes))
print(record);(q/'contrasts.json').write_text(json.dumps(record,indent=2),encoding='utf8')
