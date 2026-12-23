from pathlib import Path as P
import hashlib,json,numpy as np
from .paired_stats import summarize
root=P('docs/results/one-sketch');q=root/'sq_go05'
for f,h in json.loads((root/'pre.json').read_text()).items():assert hashlib.sha256(P(f).read_bytes()).hexdigest()==h
summarize(q)
r=np.load(q/'paired.npz');r0=np.load(P('../reflection-pair-audit')/root/'sq_go04/paired.npz');assert np.array_equal(r['sketches'],r0['sketches'])
m=list(r['modes']);y=r['class_ids'];x=r['ap_all'].astype(float);h=r['hits200'].astype(float)
changes=np.array(json.loads((q/'entered_left.json').read_text()));assert changes.shape==(500,7)
assert np.array_equal(changes[:,0],r['left200'][:,m.index('query')]);assert np.array_equal(changes[:,5]-changes[:,6],h[:,m.index('shared')]-h[:,m.index('sym')])
error={}
for a in ['Z','query','sym']:
 error[a]={k:float(abs(r[k][:,m.index(a)]-r0[k][:,list(r0['modes']).index(a)]).max()) for k in ['ap_all','hits200','ap200','p100']}
draws=np.random.default_rng(42).integers(25,size=(10000,25));results={}
for control in ['sym','mean_logits','perm','residual','shrink','entropy','query','Z']:
 i,j=m.index('shared'),m.index(control);d=100*(x[:,i]-x[:,j]);g=h[:,i]-h[:,j];lo,hi=np.quantile(np.array([d[y==k].mean() for k in range(25)])[draws].mean(1),[.025,.975]);results[control]=[d.mean(),lo,hi,g.mean()]
passes=all(results[c][0]>0 and results[c][3]>0 for c in list(results)[:6]) and results['sym'][1]>0
record=dict(restart_metrics=error,fields=['delta_pp','lo95','hi95','net_hits200'],contrasts=results,passed=bool(passes),change_fields=['lost','recovered_sym','recovered_shared','only_shared','only_sym','new_in_shared','out_of_shared'],counts=changes.sum(0).tolist())
print(record);(q/'contrasts.json').write_text(json.dumps(record,indent=2),encoding='utf8')
