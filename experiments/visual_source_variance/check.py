from pathlib import Path
import numpy as np,json,hashlib
r=Path('ket-qua/anh-anh/P168');rd=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
f=r/'agg.npz';s=rd(r/'source.json');assert [f.stat().st_size,sha(f)]==s['receipt'] and sha(Path(__file__).with_name('audit.py'))==s['audit']
z=np.load(f);a=z['data'];assert a.shape==(25,4,25,4)and np.isfinite(a).all() and np.min(a[:,:,:,:2])>-1e-9
n=z['n'];assert min(n)>0 and max(n)<=100;print(n)
np.testing.assert_allclose(z['ap']*100,rd(r.parent/'P166/decision.json')['ap'],atol=1e-7)
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def stat(x):return np.round([x[0],*np.quantile(x[1:],[.025,.975])],7).tolist()
a[:,:,:,3]=a[:,:,:,2]**2
for i in range(25):a[i,:,i,:]=0
b=(B@a.sum(2).reshape(25,-1)/600).reshape(-1,4,4).transpose(2,1,0)
Q,I,M,Ds=b;W=Q+I;R=Q/W*100;T=W/Ds
ans={'N':int(n.sum()),'omitted':int(2500-n.sum())}
for i,name in enumerate(('CLIP','NP','FP','Psham')):
 ans[name]={k:stat(y[i]) for k,y in zip(['W','Q','I','M','D','Q/W%','W/D'],[W,Q,I,M,Ds,R,T])}
for k,y in zip(('H1','H2','H3'),[R[2]-50,T[1]-T[2],R[2]-R[0]]):ans[k]=stat(y)
ans['passed']=[ans[k][1]>0 for k in ('H1','H2','H3')];print(ans);(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+'\n').encode())
