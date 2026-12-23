from pathlib import Path as P
import numpy as np,json,hashlib
r=P('docs/results/one-sketch');d=r/'replay';a=r/'sq_go06';b=r/'sq_go06r'
for f,h in json.loads((d/'hash.json').read_text()).items():assert hashlib.sha256((d/f).read_bytes()).hexdigest()==h
for f in (a,b):
 s=json.loads((f/'summary.json').read_text());audit=json.loads((f/'audit.json').read_text());assert audit['rejected_two'] and all(i['passed'] for i in audit['modes'].values());assert s['paired_sha256']==hashlib.sha256((f/'paired.npz').read_bytes()).hexdigest();assert s['code_sha256']['experiments/one_sketch/worker.py']==hashlib.sha256(P('experiments/one_sketch/worker.py').read_bytes()).hexdigest()
u,v=[np.load(f/'paired.npz') for f in (a,b)];o=np.r_[0,499:0:-1];assert np.array_equal(u['sketches'],v['sketches'][o]);assert np.array_equal(u['modes'],v['modes'])
x,y=[np.array(json.loads((f/'entered_left.json').read_text())) for f in (a,b)];assert np.array_equal(x,y[o,:13]);deltas={k:float(np.max(abs(u[k]-v[k][o]))) for k in ['ap_all','hits200','ap200','p100']};assert not any(deltas.values())
A,B,C,D=y[:,-4:].sum(0);assert (y[:,-4]+y[:,-2]==200-v['hits200'][:,list(v['modes']).index('sym')]).all()
j=dict(max_abs_deltas=deltas,shared=[B,A,B/A],others=[D,C,D/C],removed_more=bool(B/A>D/C),restart_score_vector='not compared',gallery_perturbation='not tested');print(j);(b/'verified.json').write_text(json.dumps(j,indent=2))
