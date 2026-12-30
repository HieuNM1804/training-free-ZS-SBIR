from pathlib import Path as P
import numpy as np,hashlib,csv,json
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['ext','metric','count','mean','lo','hi']]
for k in range(2):
 a=np.load(f'p960{k}.npz');z=np.load(f'p959{k}.npz');assert str(a['code'])==sha('p960.py') and str(a['ref'])==sha(f'p959{k}.npz') and all(np.array_equal(z[i],a[i])for i in ('idx','y')) and max(a['err'])<2e-6
 y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));ap,strict,rest,empty=a['stats'][:,:4].T;loss=1-ap;assert np.allclose(ap,z['mass'][:,0]);print('err cost',k,max(a['err']),a['build'],a['analysis'],a['peak']);inc,fail,ctrl,opp=a['stats'][:,4:].reshape(-1,4,6).transpose(1,2,0);assert np.allclose(fail[0],ctrl[0]);assert np.allclose(fail[0],fail[1:5].sum(0)) and np.allclose(ctrl[0],ctrl[1:5].sum(0))
 def emit(key,u,v=np.ones(len(y))):
  f=lambda w:np.bincount(y,weights=w,minlength=C);h=100*f(u);b=f(v);i=h[sel].sum(1);j=b[sel].sum(1);r=[k+1,key,int(sum(v>0)),h.sum()/b.sum(),*np.percentile(i[j>0]/j[j>0],[2.5,97.5])];rows.append(r);print(key,np.round(r[3:],3))
 emit('strict',strict);emit('tie',rest-empty);emit('empty',empty);emit('coverage',fail[0],loss);emit('coverage_diff',fail[0],inc[0]);emit('unmatched_both',inc[1],inc[0]);emit('unmatched_correct',opp[1],opp[0]);
 for i,key in enumerate(['both','sketch','photo','neither','loser_favors_winner'],1):
  emit(key+'_wrong',fail[i],fail[0]);emit(key+'_correct',ctrl[i],ctrl[0]);emit(key+'_gap',fail[i]-ctrl[i],fail[0])
with open('effects960.csv','w',newline='')as f:csv.writer(f).writerows(rows)
