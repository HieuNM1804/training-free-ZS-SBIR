"""Secondary paired comparisons. No model selection or retrieval."""
from pathlib import Path
import hashlib,json
import numpy as np
P=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
v=read(P/'validation.json');rows=[]
assert v['baseline_exact'] and v['N']==14179
for s in v['shards']:
 files=sorted((P/'segments'/str(s['shard'])).glob('*.npz'))
 assert len(files)==len(s['segments'])==71 and s['exit']==0
 for f,h in zip(files,s['segments']):
  m=read(f.with_suffix('.json'));assert sha(f)==m['sha']==h
  with np.load(f)as a:rows.append([a[k]for k in ('class_ids','ap_all','ap200','hits200','path_data','sketches')])
y,ap,p200,hits,z,names=map(np.concatenate,zip(*rows));assert len(set(names))==len(y)==14179
N=np.bincount(y);W=np.random.default_rng(42).multinomial(25,np.full(25,.04),size=10000)
metrics=dict(ap=ap,ap200=p200,win=z[:,7,:,2],other=z[:,7,:,5],rank=z[:,7,:,0],within=z[:,7,:,1],deep=z[:,3,:,1],shallow=z[:,4,:,1],hits=hits)
def stats(x):
 a=np.bincount(y,weights=x);b=(W@a)/(W@N)
 return [x.mean(),*np.quantile(b,[.025,.975]).tolist(),int(sum(a>0))]
results={}
for i,j in [(17,8),(17,11),(11,8),(17,14),(17,4),(9,8),(9,12),(16,8)]:
 key=m['modes'][i]+'-'+m['modes'][j];s=results[key]={}
 for k,x in metrics.items():
  v=x.astype(float);s[k]=stats((v[:,i]-v[:,j])*(1 if k in ('rank','within','hits') else 100))
 print(key,[(k,np.round(a,4).tolist())for k,a in s.items()]if i==17 and j in (8,11)else s['ap'])
assert abs(results['ProfileP-Best202']['ap'][0]-read(P/'paired.json')['ProfileP-Best202']['ap']['mean'])<1e-8
f=P/'photo-test.json';b=(json.dumps(dict(keys=['mean','lo','hi','positive_classes'],script=sha(Path(__file__)),results=results),indent=2,allow_nan=False)+'\n').encode()
if f.exists():assert f.read_bytes()==b
else:f.write_bytes(b)
