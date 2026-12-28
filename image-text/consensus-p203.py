from pathlib import Path
import hashlib,json,numpy as np
here=Path(__file__).resolve().parent
p=here/'P203'; meta=json.loads((p/'validation.json').read_bytes());Q=17100
A=[]
for s in meta['shards']:
 files=sorted((p/'segments'/str(s['shard'])).glob('*.npz'))
 assert len(files)==len(s['segments'])
 off=0
 for f,h in zip(files,s['segments']):
  m=json.loads(f.with_suffix('.json').read_bytes());assert h==hashlib.sha256(f.read_bytes()).hexdigest()==m['sha']
  assert m['start']==off;off=m['stop']
  i,j=map(m['modes'].index,['Best202','FP']);assert j==1
  k=m['pairs'].index([i,j]);assert m['pair_fields'][:2]==['fixed','broken']
  with np.load(f) as z:
   x=z['joint'];fixed,broken=z['pair_changes'][:,k,:2].T
   A.append(np.column_stack([z['class_ids'],z['ap_all'][:,[i,j]],x.sum((1,2,3)),x[:,:,0,:].sum((1,2)),x[:,:,1,:].sum((1,2)),fixed,broken]))
 assert off==s['queries']
a=np.vstack(A);assert len(a)==meta['N']==14179
c,t,v,b,e,other,fixed,broken=a.T
R=np.rint((Q-np.sqrt(Q**2-4*b))/2).astype(int);N=Q-R
assert np.all(R*N==b) and len(set(c))==25 and sum(set(R))<=Q
assert all(len(set(R[c==cl]))==1 for cl in set(c))
assert sum(R[c==cl][0] for cl in set(c))==Q
# In FP, a strict inversion survives in any consensus-preserving ranking
# unless counted as fixed by Best202 (KD orders, including tie resolution).
L=np.maximum(0,e-fixed);assert np.all(L<=b)
# For j-th relevant at rank j+n_j, AP loss >= n_j/(R+n_j)/R.
# Concavity permits a relaxation concentrating L into full bins plus one.
u,w=np.divmod(L,N);ub=1-(u*N/Q+w/(R+w))/R
oracle=np.maximum(t,v);assert np.all(ub+1e-6>=oracle)
result=dict(queries=len(a),gallery=Q,classes=len(set(c)),FP=100*v.mean(),Best202=100*t.mean(),label_selector=100*oracle.mean(),consensus_upper_relaxation=100*ub.mean(),unavoidable_pairs_at_least=int(L.sum()),queries_with_shared_errors=int(sum(L>0)),mean_lower_pair_error_pct=100*(L/b).mean(),positive_negative_pairs=int(b.sum()),fixed=int(fixed.sum()),broken=int(broken.sum()))
print(json.dumps(result,indent=2));Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
