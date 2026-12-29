from pathlib import Path
import numpy as np,hashlib,csv
z=np.load('p8220.npz');b=np.load('p8221.npz');r=z['results'];assert all(m['code']==hashlib.sha256(Path('p822.py').read_bytes()).hexdigest() for m in (z,b)) and np.allclose(r,b['results']);f=np.random.default_rng(42).integers(83,size=(10000,83));rows=[['method','ECE_pp','lo','hi','delta_overlap','lo','hi','first_bin_pct','drift_MAE']]
for j,name in enumerate(['unconditional','conditional','cross_source']):
 d=r[r[:,1]==j];d=d[d[:,0].argsort()];assert np.array_equal(d[:,0],np.arange(83));a=d[:,4:].reshape(83,7,5);n,o,p,u,v=a.sum(0).T;e=100*abs(p-o).sum()/n.sum();l=a[f].sum(1);ci=100*abs(l[:,:,2]-l[:,:,1]).sum(1)/l[:,:,0].sum(1);h=(d[:,3]-d[:,2])/32;row=[name,e,*np.percentile(ci,[2.5,97.5]),h.mean(),*np.percentile(h[f].mean(1),[2.5,97.5]),100*p[0]/n[0],abs(u-v).sum()/n.sum()];rows.append(row);print(name,np.round(row[1:],6));print('actual,pred',np.round(100*o/n,4),np.round(100*p/n,4))
with open('conditional822.csv','w',newline='')as g:csv.writer(g).writerows(rows)
print('test gate',rows[2][1]<=rows[1][1]*.5 and rows[2][4]>0)
