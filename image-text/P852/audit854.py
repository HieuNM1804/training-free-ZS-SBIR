from pathlib import Path
import numpy as np,hashlib,csv
rows=[['split','batch_text','batch_photo','vs807_count','vs853_count','vs807_max','vs853_max','vs807_mAP','vs853_mAP']]
for k in range(2):
 v=np.load(f'p854{k}.npz');d=np.load(f'p853{k}.npz');old=np.load(f'../P805/p807{k}.npz');sel=np.isin(old['idx'],d['idx']);assert all(np.array_equal(d[f],v[f]) and np.array_equal(d[f],old[f][sel])for f in ['idx','grp','y']);assert v['code']==hashlib.sha256(Path('p854.py').read_bytes()).hexdigest()
 a=v['ap'].astype(float);p=old['ap'][sel,0];q=d['ap'][:,0];assert all(np.array_equal(old[f][sel,0],d[f][:,0])for f in ['top','hits']);print(k,'P807 vs P853', np.count_nonzero(p-q),np.mean(abs(p-q))*100)
 for i,(m,n) in enumerate([(9,9),(25,25),(9,25),(25,9)]):
  x,y=a[:,i]-p,a[:,i]-q;row=[k+1,m,n,np.count_nonzero(x),np.count_nonzero(y),100*abs(x).max(),100*abs(y).max(),100*x.mean(),100*y.mean()];rows.append(row);print(*row)
with open('audit854.csv','w',newline='') as f:csv.writer(f).writerows(rows)
