from pathlib import Path
import sys,json,csv,numpy as np
D=Path(__file__).resolve().parent;P=D.parent/'P288';sys.path.insert(0,str(P))
from audit import read,ci,table
rows=[['ext','test','n','effect','lo','hi','win','classes','positive','negative','min_seed','max_seed']]
for k in range(2):
 p=P/'rank288a'/str(k);m,y,x=read(p);meta=json.loads((p/'single.json').read_bytes());z=np.load(p/'single.npz');assert np.array_equal(y,z['y']) and len(y)==[14179,12694][k]
 assert all(m[j]==meta[j] for j in ['model','qsha','psha','gallery','nq','n','beta'])
 vals={**m['scores'],**meta['scores']};x=np.column_stack([x,z['x'].astype(float)*100]);assert np.allclose(x.mean(0),list(vals.values()),rtol=0,atol=1e-6)
 u=dict(zip(vals,x.T));b=u['DD'][:,None]
 def take(role):return np.stack([u[role+('' if i==42 and role!='fixed' else str(i))]for i in range(42,47)],1)
 q,a,j=map(take,['sketch','photo','fixed']);print('Ext',k+1,'B Q P QP',np.round([v.mean()for v in [b,q,a,j]],5))
 z=np.load(D/f'terms{k}.npz');assert np.array_equal(y,z['y']) and all(str(z[n])==m[n]for n in ['model','qsha','psha','gallery'])
 full=z['x'][:,0::2].astype(float)*100;reduced=z['x'][:,1::2].astype(float)*100
 drift=abs(j-full);print('drift',drift.mean(),drift.max());assert drift.mean()<0.001 and j.shape==reduced.shape
 for key,arr in [('full',full),('reduced',reduced),('joint_only',full-reduced),('interaction_full',full-q-a+b),('interaction_reduced',reduced-q-a+b),('added_photo_reduced',reduced-q)]:
  v=arr.mean(0);row=[k+1,key,len(y),*ci(arr.mean(1),y),min(v),max(v)];rows.append(row);print(key,np.round(row[3:6],5),row[6:8],np.round(row[-2:],5))
 assert np.allclose(full-q-a+b,(reduced-q-a+b)+(full-reduced))
table(D/'effects.csv',rows)
