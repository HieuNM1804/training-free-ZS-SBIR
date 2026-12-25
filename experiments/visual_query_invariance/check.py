from pathlib import Path
import json,hashlib,re,numpy as np
from sampling import select
r=Path('ket-qua/anh-anh/P160');read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for f,h in read(r/'lock.json')['files'].items():assert sha(Path(__file__).parent/f)==h
rows={}
for f in sorted((r.parent/'P109/segments').glob('*/*.json')):
 m=read(f);p=f.with_suffix('.npz');assert sha(p)==m['sha'];ii=[m['modes'].index(k)for k in ('CLIP','NP','FP','Qfix','Pfix')]
 with np.load(p)as z:rows.update(zip(z['sketches'],z['ap_all'][:,ii]))
keys=sorted(rows);ids=select(keys);assert hashlib.sha256('\n'.join(keys).encode()).hexdigest()=='2ceb483d56e3367320ce7c4df566fa72fc73595c260dd4e963d4ef4f7b175b12'
src=lambda i:re.sub(r'-\d+\.png$','',keys[i]);assert all(src(i)==src(j)for i,j in zip(ids[::2],ids[1::2]))
assert len(set(map(src,ids)))==500
for k in ['P154','P157']:assert not set(map(src,ids))&{src(t[0])for t in read(r.parent/k/'observed.json')}
t=read(r/'observed.json');assert [a[0]for a in t]==ids
obs=np.array([a[1]for a in t]);cl,np0,fp,q,p=np.stack([rows[keys[i]] for i in ids]).T*100
x=np.column_stack((obs,q-np0,fp-p,np0));assert x.shape==(1000,7)
B=np.vstack([np.ones(25),np.ones((25,25))-np.eye(25),np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000)])
def ci(a):return np.round([a[0],*np.quantile(a[26:],[.025,.975]),min(a[1:26]),max(a[1:26])],7).tolist()
g=(x[::2]-x[1::2]).reshape(25,20,-1);M=np.einsum('ab,bni,bnj->aij',B,g,g,optimize=True)
A=B@obs.reshape(25,40,4).mean(1)/B.sum(1,keepdims=True)
c=lambda i,j:ci(M[:,i,j]/np.sqrt(M[:,i,i]*M[:,j,j]))
o={'sha':sha(r/'observed.json'),'flip':ci(A[:,3]),'affine':ci(A[:,2]),'H1':ci(A[:,0]),'H1delta':ci(A[:,0]-A[:,1]),'H2':c(2,4),'H3':c(0,4),'corrNP':c(2,6),'checkFP':c(2,5)};print(o);(r/'decision.json').write_bytes((json.dumps(o,indent=2)+'\n').encode())
