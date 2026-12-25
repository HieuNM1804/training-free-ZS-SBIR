from pathlib import Path
import json, numpy as np, hashlib
D=Path('ket-qua/side-fp49-b1-z')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
load=lambda p:json.loads(p.read_bytes())
assert sha(D/'runtime.tgz')==load(D/'launch.json')['sha']
raw=[];ids=[];ys=[];hs=set()
for k in range(2):
 d=D/str(k);s=load(d/'summary.json');a=load(d/'audit.json')
 assert a['rejected_two'] and all(v['passed'] and v['max_abs']==0 for v in a['modes'].values())
 assert sha(d/'paired.npz')==s['paired_sha256'] and sha(d/'audit.json')==s['audit_sha256'] and s['worker']['photos']==17100
 hs.add(s['gallery_rgb_sha256']);z=np.load(d/'paired.npz');m=list(z['modes']);names=list(z['classes'])
 raw.append(np.stack([z[x] for x in s['fields']],-1).astype(float)*100);ys.extend(z['class_ids']);ids.extend(z['sketches'])
 assert hashlib.sha256('\n'.join(z['sketches']).encode()).hexdigest()==s['query_ids_sha256']
assert len(hs)==1 and len(set(ids))==len(ids)==14179 and len(set(ys))==25
r=np.concatenate(raw);y=np.array(ys);c=np.bincount(y)
assert r.shape==(14179,9,4) and np.isfinite(r).all()
tot=np.stack([r[y==k].sum(0) for k in range(25)])
a=np.random.default_rng(42).integers(0,25,(10000,25));est=tot[a].sum(1)/c[a].sum(1)[:,None,None]
report={'fields':s['fields'],'runtime':sha(D/'runtime.tgz'),'paired':sha(D/'paired.tgz'),'seed':42,'bootstrap':len(a),'gallery':list(hs),'scores':{}}
for i,mode in enumerate(m):
 j=i//3*3
 entry=dict(metrics=r[:,i].mean(0).tolist(),delta=(r[:,i]-r[:,j]).mean(0).tolist(),ci=np.percentile(est[:,i]-est[:,j],[2.5,97.5],axis=0).T.tolist(),classes_up=(tot[:,i]>tot[:,j]).sum(0).tolist())
 report['scores'][mode]=entry
 print(mode,np.round(entry['metrics'],5),np.round(entry['delta'],5),np.round(np.array(entry['ci'])[[0,2]],4),entry['classes_up'])
(D/'report.json').write_text(json.dumps(report,indent=2))
