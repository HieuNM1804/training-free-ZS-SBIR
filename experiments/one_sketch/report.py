from pathlib import Path as P
import hashlib,json,numpy as np
from .paired_stats import summarize
root=P('docs/results/one-sketch');q=root/'sq_go06'
for f,h in json.loads((root/'pre.json').read_text()).items():assert hashlib.sha256(P(f).read_bytes()).hexdigest()==h
summarize(q)
r=np.load(q/'paired.npz');r0=np.load(P('../reflection-word-transfer')/root/'sq_go05/paired.npz');assert np.array_equal(r['sketches'],r0['sketches'])
m=list(r['modes']);y=r['class_ids'];x=r['ap_all'].astype(float);h=r['hits200'].astype(float)
a=np.array(json.loads((q/'entered_left.json').read_text()));assert a.shape==(500,13)
i=m.index('layout');j=m.index('sym')
assert np.array_equal(a[:,0]-a[:,1],h[:,i]-h[:,j]);assert np.array_equal(a[:,5]-a[:,6],a[:,7]-a[:,8])
assert abs(a[:,11:13].sum(1)-x[:,i]).max()<2e-6
assert abs(a[:,9:11].sum(1)-x[:,j]).max()<2e-6
assert np.array_equal(h[:,j],r0['hits200'][:,list(r0['modes']).index('sym')])
draws=np.random.default_rng(42).integers(25,size=(10000,25));results={}
for control in ['sym','reverse','perm','vcd','diff','blank','Z']:
 b=m.index(control);d=100*(x[:,i]-x[:,b]);g=h[:,i]-h[:,b];dc=np.array([d[y==k].mean() for k in range(25)]);lo,hi=np.quantile(dc[draws].mean(1),[.025,.975]);results[control]=[d.mean(),lo,hi,g.mean(),int((d>0).sum()),int((d<0).sum()),int((dc>0).sum()),int((dc<0).sum())]
z=a.sum(0)
record=dict(fields=['delta_pp','lo95','hi95','net_hits200','up','down','classes_up','classes_down'],contrasts=results,flows=dict(zip('in200 out200 false200 shared_null removed_shared inversions_base inversions_test fixed broken'.split(),z[:9].astype(int).tolist())),segments_delta_pp=((z[11:13]-z[9:11])/5).tolist(),nonoverlap_exit_rate='unobserved; criterion not established',rank_gate=bool(all(v[0]>0 and v[3]>0 for v in results.values()) and results['sym'][1]>0 and z[7]>z[8]))
print(record);(q/'contrasts.json').write_text(json.dumps(record,indent=2),encoding='utf8')
