from pathlib import Path
import hashlib,json,numpy as np
p=Path(__file__).resolve().parent
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(p/'direction-check.md')=='c1bf068bdedba5b5e6dee7502b29c7d6762312c8d4ead056993400a1e95d3f08'
files=sorted((p/'segments').glob('*/*.npz'));assert len(files)==142
data=[]
for f in files:
 m=json.loads(f.with_suffix('.json').read_text('utf8'));assert m['sha']==sha(f)
 assert [m['modes'][i] for i in (8,10,14,15)]==['Best202','RealOrder','QProfile','PProfile']
 with np.load(f)as z:data.append((z['sketches'],z['class_ids'],z['ap_all'],z['ap200'],z['path_data'][:,7,:,2],*[z[k] for k in m['fields'][-4:]]))
s,y,*a=[np.concatenate(v) for v in zip(*data)];assert len(set(s))==len(y)==14179 and len(set(y))==25
ix=y>=8;y=y[ix]-8;assert len(set(y))==17
W=np.random.default_rng(42).multinomial(17,np.full(17,1/17),size=10000);n=np.bincount(y)
def ci(x):
 t=np.bincount(y,weights=x);return dict(mean=x.mean(),ci95=np.quantile(W@t/(W@n),[.025,.975]).tolist(),up=int((t>0).sum()),by_class=(t/n).tolist())
res={}
for name,v in zip(['ap','ap200','source',*m['fields'][-4:]],a):
 b,o,q,h=100*v[ix][:,[8,10,14,15]].astype(float).T
 res[name]={k:ci(d) for k,d in dict(q_minus_p=q-h,cross=b+o-q-h,sketch=b-h,photo=b-q).items()}
for k,g in res['ap'].items():np.testing.assert_allclose(g['mean'],sum(res[n][k]['mean'] for n in m['fields'][-4:]),atol=1e-5)
x=res['ap']['q_minus_p'];z=res['ap']['cross'];info=dict(n=len(y),classes=m['classes'][8:],results=res,condition=bool(x['ci95'][0]>0 and x['up']>=12),interaction=bool(z['ci95'][0]>0),plan=sha(p/'direction-check.md'))
print('direction check',x,z);(p/'direction-check.json').write_text(json.dumps(info,indent=2),'utf8')
