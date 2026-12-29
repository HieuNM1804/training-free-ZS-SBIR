from pathlib import Path
import numpy as np,hashlib,csv
R=[['s_range','n','actual_pct','lo','hi','predicted_pct','excess_pp','lo','hi','real_log','pred_log','cross_pct','margin_drift','lo','hi']]
z=np.load('p8210.npz');b=np.load('p8211.npz');assert all(u['code']==hashlib.sha256(Path('p821.py').read_bytes()).hexdigest() for u in (z,b));a=z['results'];assert np.allclose(a,b['results']);print('ref',a.shape,a[:,:,0].sum());idx=np.random.default_rng(42).integers(83,size=(10000,83))
for j,name in enumerate(['0-.25','.25-.5','.5-1','1-2','2-3','3-4','>4']):
 n,o,p,v,w,h,_,_,_,d=a[:,j].T
 def stat(q):return [q.sum()/n.sum(),*np.percentile(q[idx].sum(1)/n[idx].sum(1),[2.5,97.5])]
 row=[name,n.sum(),*stat(o*100),stat(p*100)[0],*stat((p-o)*100),stat(v)[0],stat(w)[0],stat(h*100)[0],*stat(d)];R.append(row);print(name,np.round(row[1:],5))
with open('cal821.csv','w',newline='')as f:csv.writer(f).writerows(R)
