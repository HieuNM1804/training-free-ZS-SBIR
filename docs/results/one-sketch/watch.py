from pathlib import Path as P
import numpy as np,json,hashlib,sys,subprocess,time
sys.path.insert(0,'.');r=P('docs/results/one-sketch');a=r/'sq_go07r';b=P('../residual-visual-pair-audit')/r/'sq_go07'
for _ in range(24):
 if (a/'summary.json').exists():break
 if (a/'failure.json').exists():raise RuntimeError((a/'failure.json').read_text())
 subprocess.run([sys.executable,'-X','utf8','../../.review/sq_check.py'],check=True)
 if not (a/'summary.json').exists():time.sleep(24)
from experiments.one_sketch.paired_stats import summarize
summarize(a)
for f,h in json.loads((r/'pre.json').read_text()).items():assert hashlib.sha256(P(f).read_bytes()).hexdigest()==h
u,v=[np.load(p/'paired.npz') for p in (a,b)]
for k in ['sketches','modes','ap_all','hits200','p100','ap200']:assert np.array_equal(u[k],v[k])
assert json.loads((a/'first.json').read_text())==json.loads((b/'first.json').read_text())
m=list(u['modes']);y=u['class_ids'];x=np.array(json.loads((a/'entered_left.json').read_text()));j=m.index('sym');assert x.shape==(500,4,len(m),9);assert not x[:,:,j,[2,3,6,7]].any();assert x[:,:3,j,8].sum()==4520
h=x[:,:3].sum(1);d=h[:,:,2]-h[:,:,3];draws=np.random.default_rng(42).integers(25,size=(10000,25));out={}
for k,name in enumerate(m):
 v=d[:,m.index('scramble')]-d[:,k];z=np.array([v[y==i].mean() for i in range(25)]);ci=np.quantile(z[draws].mean(1),[.025,.975]);out[name]=[int(d[:,k].sum()),v.mean(),*ci.tolist()]
print(out);(a/'contrasts.json').write_text(json.dumps(dict(columns=['strict_net','scramble_minus_mode_per_q','lo95','hi95'],ties=int(h[:,j,4:6].sum()),strict=int(h[:,j,0:2].sum()),result=out),indent=2))
