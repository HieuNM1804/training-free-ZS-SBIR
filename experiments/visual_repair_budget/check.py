from pathlib import Path
import json,hashlib,numpy as np
r=Path('ket-qua/anh-anh/P147');H=[];C=[];A=[];Q=[];hashes=[]
for p in sorted((r/'segments').glob('*/*.json')):
 u=p.with_suffix('.npz');m=json.loads(p.read_bytes());assert hashlib.sha256(u.read_bytes()).hexdigest()==m['sha']
 with np.load(u)as z:H.append(z['path_data']);C.extend(z['class_ids']);A.extend(z['ap_all'][:,0]);Q.extend(z['sketches']);hashes.append(m['sha'])
h=np.concatenate(H);assert len(C)==14179;np.testing.assert_allclose(h[:,:3,0,0].sum(1),1-np.array(A),atol=2e-6)
B=np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000)
def ci(x,y):
 a=np.bincount(C,weights=x);b=np.bincount(C,weights=y);return np.round(100*np.r_[a.sum()/b.sum(),np.quantile((B@a)/(B@b),[.025,.975])],4)
import re
assert len(set(Q))==14179 and len(hashes)==142
_,id,n=np.unique([str(i)+'/'+re.sub(r'-\d+$','',Path(q).stem) for i,q in zip(C,Q)],return_inverse=True,return_counts=True);assert len(n)==2500
np.testing.assert_allclose(h[:,0,11,1],h[:,0,0,0]);assert (h[:,0,12,1:3]==0).all()
out={'sha':hashlib.sha256(''.join(hashes).encode()).hexdigest()}
for key,w in [('query',np.ones(len(C))),('source',1/n[id])]:
 o=out[key]={}
 def stat(x,d=1.):return ci(w*x,w*d).tolist()
 e=h[:,0,0,0];strict=h[:,:2,0,0].sum(1)
 o['E']=stat(e);o['strict']=stat(strict)
 for k in ['FP','Psham','B00','P01','Qproj']:
  j=m['modes'].index(k);rem=h[:,:2,j,0]-h[:,:2,j,1]-h[:,:2,j,2];assert rem.min()>-1e-12
  other=strict-e
  d=o[k]=dict(fixed=stat(h[:,0,j,1],e),tied=stat(h[:,0,j,2],e),remaining=stat(rem[:,0]),other=stat(rem[:,1]),share=stat(rem[:,0],rem.sum(1)),outside_rate=stat(rem[:,1],other),raw=stat(h[:,0,j,4],e),share_raw=stat(e-h[:,0,j,4]-h[:,0,j,5],strict-h[:,:2,j,4:6].sum((1,2))))
  if k in ('FP','Psham'):print(key,k,d)
(r.parent/'P153'/'decision.json').write_bytes((json.dumps(out,indent=2)+'\n').encode())
