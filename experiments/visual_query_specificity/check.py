from pathlib import Path
import json,hashlib,numpy as np
from sampling import select
r=Path('ket-qua/anh-anh/P154');read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(r/'observed.json')==read(r/'decision.json')['sha']
idx=[];ap=[]
for name in ['P147','P148']:
 rows={}
 for f in sorted((r.parent/name/'segments').glob('*/*.json')):
    m=read(f);p=f.with_suffix('.npz');assert sha(p)==m['sha'];ii=[m['modes'].index(k)for k in ('CLIP','FP','Psham')]
    with np.load(p)as z:rows.update(zip(z['sketches'],z['ap_all'][:,ii]))
 assert len(rows)==14179;idx.append(sorted(rows));ap.append(np.stack([rows[k]for k in sorted(rows)]))
assert idx[0]==idx[1];np.testing.assert_array_equal(*ap)
ids=select(idx[0]);assert hashlib.sha256('\n'.join(idx[0]).encode()).hexdigest()=='2ceb483d56e3367320ce7c4df566fa72fc73595c260dd4e963d4ef4f7b175b12'
t=read(r/'observed.json');assert [a[0]for a in t]==ids
x=np.column_stack((np.array([a[1]for a in t]),ap[0][ids]*100.));assert x.shape==(1250,5)
base=r.parent/'P128';parts=[]
for j in range(2):
 f=base/f'obs{j}.npz';assert sha(f)==read(base/f'done{j}.json')['sha'];parts.append(np.load(f)['hist'])
# P128 used strided worker shards. Verify the join by ID using the archived P109 evaluator files.
lookup={}
for fn in sorted((r.parent/'P109'/'segments').glob('*/*.json')):
    meta=read(fn);buf=fn.with_suffix('.npz');assert sha(buf)==meta['sha'];cols=[meta['modes'].index(k)for k in ('CLIP','FP','NP','Qfix','Pfix')]
    with np.load(buf)as z:
        for a,b in zip(z['sketches'],z['ap_all'][:,cols]):assert a not in lookup;lookup[a]=b
assert sorted(lookup)==idx[0];ref=np.stack([lookup[a]for a in idx[0]])
h=np.empty((14179,17))
for k,t0 in enumerate(parts):h[k::2]=t0
np.testing.assert_allclose(h[:,2:7],ref,rtol=0,atol=1.e-6)
np.testing.assert_allclose(h[:,2:4],ap[0][:,:2],atol=1.e-6,rtol=0)
assert np.array_equal(h[ids[::2],1],h[ids[1::2],1]);clip,fp,np0,q,p=h[ids,2:7].T*100
x=np.column_stack([x[:,:2],q-np0,fp-p,q-p,np0,fp-np0,x[:,4]-fp,p-np0,fp-q])
d=x[::2]-x[1::2];g=d.reshape(25,25,10);G=np.einsum('bni,bnj->bij',g,g)
B=np.vstack([np.ones(25),np.ones((25,25))-np.eye(25),np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000)])
M=np.einsum('ab,bij->aij',B,G)
def summary(v):return np.round([v[0],*np.quantile(v[26:],[.025,.975]),v[1:26].min()],6).tolist()
out={'sha':sha(r/'observed.json'),'mean':x.mean(0).tolist()};passed=True
for i,name in enumerate(['Q-NP','FP-P','Q-P','NP','FP-NP','sham-FP','P-NP','FP-Q'],2):
 def corr(A):return A[:,0,i]/np.sqrt(A[:,0,0]*A[:,i,i])
 N=M-M[:,:,1:2]*M[:,1:2,:]/M[:,1:2,1:2]
 a,b=summary(corr(M)),summary(corr(N));out[name]=[a,b]
 if i<5:passed&=min(b[1],b[3])>0
out['passed']=passed;print(out);(r.parent/'P155'/'decision.json').write_bytes((json.dumps(out,indent=2)+'\n').encode())
