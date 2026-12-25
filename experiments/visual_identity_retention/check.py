from pathlib import Path
import numpy as np,json,hashlib
r=Path('ket-qua/anh-anh/P185');rd=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
f=r/'agg.npz';s=rd(r/'source.json');assert [f.stat().st_size,sha(f)]==s['receipt'] and sha(Path(__file__).with_name('audit.py'))==s['audit']
z=np.load(f);A=z['data'];n=z['n'];assert A.shape==(25,4,4,4) and n.shape==(25,4) and np.isfinite(A).all()
assert np.all(n[:,1]==n[:,2]) and (n[:,1]<=n[:,0]).all() and n[:,3].sum()==2291*99
np.testing.assert_allclose(z['ap'],np.load(r.parent/'P184/agg.npz')['ap'],atol=1e-9)
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def stat(x):return np.round([x[0],*np.quantile(x[1:],[.025,.975])],6).tolist()
ans={};win=[]
for i,key in enumerate(('difficult','matched_low','matched_rest','one_way')):
 mass=(B@n[:,i]);assert min(mass)>0
 a=100*(B@A[:,i,:,0])/mass[:,None];win.append(a);g={}
 for k,m in enumerate(('CLIP','NP','FP','Psham')):
  g[m]={l:stat(factor*(B@A[:,i,k,j])/mass) for j,l,factor in [(0,'win',100),(1,'margin',1000),(2,'both',100),(3,'tie',100)] if i<3 or j<2}
 g['N']=int(mass[0]);g['P-CLIP']=stat(a[:,3]-a[:,0]);ans[key]=g
ans['rest-low']=stat(win[2][:,3]-win[1][:,3]);xx=ans['difficult'];ans['passed']=[xx['Psham']['win'][1]>50,xx['CLIP']['win'][1]>50,xx['P-CLIP'][1]>0,ans['rest-low'][1]>0,ans['one_way']['Psham']['win'][1]>50]
(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+chr(10)).encode());print(ans)
