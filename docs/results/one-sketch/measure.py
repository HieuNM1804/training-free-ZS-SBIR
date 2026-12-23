from pathlib import Path as P
import numpy as np,json,hashlib,sys,subprocess,time
r=P('docs/results/one-sketch');o=r/sys.argv[1];sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
for _ in range(30):
 if (o/'summary.json').exists() or (o/'failure.json').exists():break
 v=subprocess.run([sys.executable,'-X','utf8',str(r/'get.py')],capture_output=True,encoding='utf8');print(v.stdout[:190],v.stdout[-235:],v.stderr[-270:],flush=True)
 if (o/'summary.json').exists() or (o/'failure.json').exists():break
 time.sleep(26)
if (o/'failure.json').exists():print((o/'worker.stderr').read_text()[-1000:]);raise SystemExit(1)
s=json.loads((o/'summary.json').read_bytes());a=json.loads((o/'audit.json').read_bytes());assert a['rejected_two'] and all(x['passed'] for x in a['modes'].values());assert sha(o/'paired.npz')==s['paired_sha256'];assert sha(o/'audit.json')==s['audit_sha256']
for f,h in json.loads((r/'pre.json').read_bytes())['sha'].items():assert sha(P(f))==h,f
z=np.load(o/'paired.npz');assert len(z['sketches'])==900
m=list(z['modes']);d={};assert m==['CLIP','Z','plain','rank','mass','average']
for w,job,sl in [('prompt-transport-probe','09',slice(0,400)),('residual-visual-pair-ties','07r',slice(400,None))]:
 prev=np.load(P('..')/w/r/('sq_go'+job)/'paired.npz');assert np.array_equal(z['sketches'][sl],prev['sketches'])
 for mode,k in [('Z',1),('fixed',2)][:2 if job=='09' else 1]:
  j=list(prev['modes']).index(mode);print(job,mode,'max AP drift',abs(z['ap_all'][sl,k]-prev['ap_all'][:,j]).max())
 c=z['class_ids'][sl];g=np.stack([z[x][sl].astype(float)*(100 if i<3 else 1) for i,x in enumerate(s['fields'])],-1)
 assert np.isfinite(g).all() and np.array_equal(g[:,:,3]-g[:,1:2,3],g[:,:,4]-g[:,:,5]);rng=np.random.default_rng(42);draw=rng.integers(25,size=(10000,25));rows=d[job]={}
 for j,k in enumerate(m):
  rows[k]=g[:,j].mean(0).tolist();print(k,np.round(rows[k],3))
 _,a,b,u,v,h=g.transpose(1,0,2)
 for k,x in dict(rank_minus_mass=u-v,rank_Z=u-a,plain_mass=b-v,mass_Z=v-a,plain_rank=b-u,interaction=b-u-v+a,plain_Z=b-a,avg_Z=h-a,avg_plain=h-b).items():
  cl=np.stack([x[c==i].mean(0) for i in range(25)]);rows[k]=[cl[:,0].mean(),*np.quantile(cl[draw,0].mean(1),[.025,.975]),cl[:,3].mean(),int((cl[:,0]>0).sum())];print(k,np.round(rows[k],3))
(o/'contrasts.json').write_text(json.dumps(d,indent=2));print('meta',s['seconds'],s['mean_worker_roundtrip_s'],s['worker']['peak'])
