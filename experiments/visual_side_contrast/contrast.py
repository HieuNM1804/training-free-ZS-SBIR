"""P132. Post-evaluation summaries, no model calls or query vectors."""
import hashlib,json
from pathlib import Path
import numpy as np
D=Path('ket-qua/anh-anh/P132');src=D.parent/'P131'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rd=lambda p:json.loads(p.read_bytes())
v=rd(src/'validation.json');assert v['N']==14179 and v['baseline_exact']
fields='class_ids sketches ap_all ap200 hits200 path_data pair_changes'.split()
rows=[]
for i,sh in enumerate(v['shards']):
 files=sorted((src/'segments'/str(i)).glob('*.npz'))
 assert [sha(f) for f in files]==sh['segments'] and sh['exit']==0
 for p in files:
  meta=rd(p.with_suffix('.json'))
  with np.load(p) as z:rows.append({k:z[k] for k in fields})
g=lambda k:np.concatenate([r[k] for r in rows])
y=g('class_ids');assert len(y)==len(np.unique(g('sketches')))==14179
m=meta['modes'];ap=100*g('ap_all').astype(float);short=100*g('ap200').astype(float);hits=g('hits200').astype(float)
path=g('path_data');fp=path[:,0];pairs=g('pair_changes');bands=path[:,3:]
print('bases',(100-100*path[0,:3,0,0]),ap[0],m)
assert np.allclose(100-100*fp[:,:,0],ap[:,1,None],atol=0.0001,rtol=0)
np.testing.assert_allclose((fp[:,:,9]-fp[:,:,10]+fp[:,:,11])*100,ap-ap[:,1,None],atol=0.0001,rtol=0)
assert np.allclose(bands[:,:,:,10].sum(1)*100,ap-ap[:,1,None],atol=0.0001,rtol=0)
for j,(a,b) in enumerate(meta['pairs']):
 if b==1:np.testing.assert_array_equal(fp[:,a,12:14],pairs[:,j,:2]);np.testing.assert_array_equal(pairs[:,j,4]-pairs[:,j,5],hits[:,a]-hits[:,1])
w=np.bincount(y);draw=np.random.default_rng(42).multinomial(25,[.04]*25,size=10000)
def ci(x):
 t=np.bincount(y,weights=x);u=draw@t/(draw@w);l=(t.sum()-t)/(w.sum()-w)
 return [x.mean(),*np.quantile(u,[.025,.975]),int((t>0).sum()),l.min(),l.max()]

q,p,b,r,t,g=7,8,6,13,14,9
a=bands.sum(1);tail=bands[:,2];stats=dict(AP=ap,AP200=short,hits=hits,repair=100*fp[:,:,9],harm=100*fp[:,:,10],reweight=100*fp[:,:,11],fixed=fp[:,:,12],broken=fp[:,:,13],margin=fp[:,:,1]-fp[:,:,2],zmargin=fp[:,:,5]-fp[:,:,6],matched=100*(a[:,:,4]-a[:,:,5]),deep=100*(tail[:,:,4]-tail[:,:,5]),deepAP=100*tail[:,:,10])
E={'Q':([q],[1]),'P':([p],[1]),'Both':([b],[1]),'Qv':([q],[r]),'Pv':([p],[t]),'Bv':([b],[g]),'gap':([p,r],[q,t]),'interact':([b,1],[q,p]),'angle_interact':([g,1],[r,t]),'cut_int':([5,1],[11,12]),'photo_after_q':([b],[q]),'q_after_photo':([b],[p])}
results={}
for k,(plus,minus) in E.items():
 results[k]={n:ci(x[:,plus].sum(1)-x[:,minus].sum(1)) for n,x in stats.items()}
 print(k,' '.join(n+'='+','.join('%.4f'%e for e in results[k][n][:3]) for n in ('AP','hits','matched','deep','deepAP')))
for k in ('Q','P','Both','Qv','Pv'):
 print(k,{n:round(v[0],6) for n,v in results[k].items()})
print('fingerprints',sha(src/'validation.json'),sha(D/'plan.md'))
obj=dict(seed=42,draws=10000,sha=sha(Path(__file__)),input=sha(src/'validation.json'),plan=sha(D/'plan.md'),format=['mean','low','high','classes_up','loo_min','loo_max'],effects=results)
file=D/'effects.json';raw=json.dumps(obj,indent=2).encode()
if file.exists():assert file.read_bytes()==raw
else:file.write_bytes(raw)
