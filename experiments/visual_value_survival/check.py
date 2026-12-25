from pathlib import Path
import json,hashlib,numpy as np
from sampling import select
r=Path('ket-qua/anh-anh/P157');read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for f,h in read(r/'lock.json')['files'].items():assert sha(Path(__file__).parent/f)==h
idx=[];rows={}
for f in sorted((r.parent/'P147/segments').glob('*/*.json')):
 m=read(f);p=f.with_suffix('.npz');assert sha(p)==m['sha'];ii=[m['modes'].index(k) for k in ('CLIP','FP','Psham','B10')]
 with np.load(p)as z:
  rows.update(zip(z['sketches'],np.column_stack([z['ap_all'][:,ii],z['path_data'][:,7,1,2]])))
idx=[sorted(rows)]
ids=select(idx[0]);assert hashlib.sha256('\n'.join(idx[0]).encode()).hexdigest()=='2ceb483d56e3367320ce7c4df566fa72fc73595c260dd4e963d4ef4f7b175b12'
t=read(r/'observed.json');assert [a[0]for a in t]==ids
old={p[0] for p in read(r.parent/'P154/observed.json')};assert not old.intersection(ids)
obs=np.array([a[1] for a in t]);clip,fp,ps,b10,src=np.stack([rows[idx[0][i]] for i in ids]).T*100
x=np.column_stack((obs[:,:2],fp-b10,fp,src,clip,ps,obs[:,2]));assert x.shape==(1000,8)
d=x[::2]-x[1::2];g=d.reshape(25,20,8);G=np.einsum('bni,bnj->bij',g,g)
B=np.vstack([np.ones(25),np.ones((25,25))-np.eye(25),np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000)])
M=np.einsum('ab,bij->aij',B,G)
def summary(v):return np.round([v[0],*np.quantile(v[26:],[.025,.975]),v[1:26].max()],6).tolist()
out={'sha':sha(r/'observed.json'),'mean':x.mean(0).tolist()};passed=True
for i,name in enumerate(['FPminusB10','FP','src','CLIP','Psham'],2):
 def corr(A):return A[:,0,i]/np.sqrt(A[:,0,0]*A[:,i,i])
 N=M-M[:,:,1:2]*M[:,1:2,:]/M[:,1:2,1:2]
 a,b=summary(corr(M)),summary(corr(N));out[name]=[a,b]
 if i<4:passed&=max(a[2],b[2])<0
out['passed']=passed;print(out);(r/'decision.json').write_bytes((json.dumps(out,indent=2)+'\n').encode())
