from pathlib import Path as P
import sys,json,runpy,hashlib,numpy as np,io,contextlib
sys.path[:0]=['.','../../.review'];import rg_bridge as rb
r=P('docs/results/one-sketch');a=r/'sq_go07';d=P('../spatial-word-dependence')/r
for f,h in json.loads((r/'pre.json').read_text()).items():assert hashlib.sha256(P(f).read_bytes()).hexdigest()==h
if not (a/'summary.json').exists():
 z=rb.run("print('running7' if 'sq7_proc' in globals() else 'pending7',sq_rproc.poll(),(sq_rhome/'log').read_text()[-150:])",'check7')
 if 'running7' not in z:sys.exit()
 script=P('../../.review/sq_check.py').read_text().replace('sq_home','sq7_home').replace('sq_proc','sq7_proc');exec(script,{})
if not (a/'summary.json').exists():sys.exit()
from experiments.one_sketch.paired_stats import summarize
with contextlib.redirect_stdout(io.StringIO()):summarize(a)
t=np.load(a/'paired.npz');prev=np.load(d/'sq_go06/paired.npz');assert np.array_equal(t['sketches'],prev['sketches']);m=list(t['modes']);y=t['class_ids']
x=np.array(json.loads((a/'entered_left.json').read_text()),dtype=np.int64);assert x.shape==(500,4,len(m),4);assert (x[:,:,:,2:]<=x[:,:,:,:2]).all();assert (x[:,:,:,:2]==x[:,:,:1,:2]).all()
net=x[:,:,:,2]-x[:,:,:,3];head=net[:,:3].sum(1);draw=np.random.default_rng(42).integers(25,size=(10000,25));results={}
for k,name in enumerate(m):
 v=head[:,m.index('scramble')]-head[:,k];dc=np.array([v[y==i].mean() for i in range(25)]);ci=np.quantile(dc[draw].mean(1),[.025,.975]);results[name]=dict(net_by_zone=net[:,:,k].sum(0).tolist(),head_total=int(head[:,k].sum()),scramble_minus_control=v.mean(),lo=ci[0],hi=ci[1],ap=100*float(t['ap_all'][:,k].mean()))
print(results);(a/'contrasts.json').write_text(json.dumps(results,indent=2))
