from pathlib import Path
import numpy as np,json,hashlib
r=Path('ket-qua/anh-anh/P166');rd=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
f=r/'agg.npz';s=rd(r/'source.json');assert [f.stat().st_size,sha(f)]==s['receipt'] and sha(Path(__file__).with_name('posthoc.py'))==s['posthoc']
z=np.load(f);a=z['data'];assert a.shape==(25,2,4,2,17) and np.isfinite(a).all() and z['max_error']<2e-6
n=z['n'];assert sum(n)==14179 and min(n)>0
np.testing.assert_allclose(a[:,:,:,0,0].sum(0)/14179,np.tile(1-z['ap'],(2,1)),atol=2e-6)
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def stat(x):return np.round([x[0],*np.quantile(x[1:],[.025,.975])],7).tolist()
ans={'max_error':float(z['max_error']),'ap':(100*z['ap']).tolist()}
for l,key in enumerate(['all','deep']):
 t=(B@a.mean(1)[:,:,l].reshape(25,-1)).reshape(-1,4,17).transpose(1,2,0);d={}
 for k,name in enumerate(['CLIP','NP','FP','Psham']):
  v=t[k];d[name]={j:stat(100*v[u]/v[0]) for j,u in [('ties',1),('F',2),('E',3),('new',14),('common',10),('fixFP',7)]};d[name].update(m=stat(v[4]/v[0]),meanF=stat(v[5]/v[0]),meanE=stat(v[6]/v[0]),loss=stat(100*v[0]/(B@n)))
 v=t[0];assert min(v[8])>0;d['H2']=stat(100*(t[0,2]/t[0,0]-t[3,2]/t[3,0]));d['H3']=stat(100*v[9]/v[8]);d['gainM']=stat(v[8]/v[7]);ans[key]=d
ans['passed']=[ans['all']['CLIP']['F'][1]>50,ans['all']['H2'][1]>20,ans['all']['H3'][1]>50,ans['deep']['Psham']['E'][1]>50]
print(ans);(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+'\n').encode())
