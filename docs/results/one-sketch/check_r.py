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
for f,h in json.loads((r/'pre09r.json').read_bytes()).items():assert sha(P(f))==h,f
z=np.load(o/'paired.npz');ids=lambda z:set(x.rsplit('-',1)[0] for x in z['sketches']);assert len(ids(z))==400
for w,job in [('paired-detailed-language','08b'),('residual-visual-pair-ties','07r'),('one-sketch-specificity','01')]:
 prev=np.load(P('..')/w/r/('sq_go'+job)/'paired.npz');print(w,len(ids(z)&ids(prev)))
m=list(z['modes']);c=z['class_ids'];g=np.stack([z[x].astype(float)*(100 if x in ['ap_all','p100','ap200'] else 1) for x in s['fields']],axis=-1)
assert np.isfinite(g).all() and np.array_equal(g[:,:,3]-g[:,1:2,3],g[:,:,4]-g[:,:,5]);rng=np.random.default_rng(42);draw=rng.integers(25,size=(10000,25));d={}
for j,k in enumerate(m):
 row=dict(means=g[:,j].mean(0).tolist());d[k]=row
 for b in ['Z','fixed','mean','swap','cycle3','mean3']:
  delta=g[:,j]-g[:,m.index(b)];x=np.stack([delta[c==i].mean(0) for i in range(25)])
  row[b]=[x[:,0].mean(),*np.quantile(x[draw,0].mean(1),[.025,.975]),x[:,3].mean(),int((x[:,0]>0).sum()),int((delta[:,0]>0).sum())]
 print(k,np.round(row['means'],3),np.round(row['Z'],3))
(o/'contrasts.json').write_text(json.dumps(d,indent=2));print('select',d['select']);print('meta',s['seconds'],s['mean_worker_roundtrip_s'],s['worker']['peak'])

b=r/'sq_go09';orig=np.load(b/'paired.npz');assert all(np.array_equal(z[k],orig[k]) for k in ('sketches','class_ids','modes',*s['fields']));assert (o/'first.json').read_bytes()==(b/'first.json').read_bytes();print('same restart');print((o/'worker.stderr').read_text()[-710:]);vals=np.array(json.loads((o/'pairs.json').read_bytes()));print(vals.shape,vals.mean(0));print('ap diff',100*(vals[:,1,2:4]-vals[:,0,2:4]).mean(0));assert vals.shape==(400,4,5)
