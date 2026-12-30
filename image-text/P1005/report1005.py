from pathlib import Path as P
import numpy as np,json,hashlib,csv
rows=[['split','method','test','n','count_or_sum','points','lo','hi']]
for k in (0,1):
 p=P('../P1004');f=p/f'p1004{k}.npz';assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((p/'sha256.json').read_text())[f.name];a=np.load(f);y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));r,n,h,h2,A,B=a['stats'].transpose(2,0,1);q=h[:,1]==0;assert q.sum()==[83,39][k] and np.all(B[q,1]==0)
 for j,name in enumerate(('visual','P376','native','both_orig','sketch_orig','photo_orig','DD')):
  def emit(key,z,m=q):
   u=np.bincount(y[m],weights=z[m],minlength=C)*100;d=np.bincount(y[m],minlength=C);b=u[sel].sum(1);v=d[sel].sum(1);row=[k+1,name,key,m.sum(),z[m].sum(),u.sum()/d.sum(),*np.percentile(b[v>0]/v[v>0],[2.5,97.5])];rows.append(row)
   if j==0:print(k+1,key,np.round(row[3:],4))
  x=h[:,j]
  for label,test in [('zero',x==0),('one',x==1),('2_9',(x>1)&(x<10)),('ge10',x>=10)]:emit(label,test)
  for tag,s in [('all',A),('200',B)]:
   d=s[:,j]-s[:,1];emit('delta_'+tag,d);emit('miss_'+tag,q*d,y>=0);emit('rest_'+tag,~q*d,y>=0);emit('net_'+tag,d,y>=0);assert np.allclose(d,q*d+~q*d)
 np.savez_compressed(f'p1005{k}.npz',idx=a['idx'],y=y,zero=q,hits=h,delta_all=A-A[:,1:2],delta_200=B-B[:,1:2])
with open('effects1005.csv','w',newline='')as f:csv.writer(f).writerows(rows)
