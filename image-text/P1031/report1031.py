from pathlib import Path as P
import csv,json,numpy as np,hashlib,datetime
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[]
for k,C in [(0,25),(1,21)]:
 f=P(f'p1031{k}.npz');ref=f'../P1028/p1028{k}.npz'
 if not f.exists():print('missing',f);continue
 a=np.load(f);b=np.load(ref);y=a['y'];v=a['out'];B,N=v[:,:2].T;U=b['out'];assert a['code']==sha('p1031.py') and a['ref']==sha(ref) and v.shape==(len(y),26) and all(np.array_equal(a[t],b[t])for t in ['y','idx']) and abs(v[:,:2]-U[:,[0,3]]).max()<1e-5 and v[:,20:25].max()<1e-5
 L=[]
 for i in range(4):
  j=i%2;z=v[:,i+2];x=v[:,j];r=v[:,6+2*i];m=v[:,7+2*i];L.append((1-2*j)*np.stack([z-x,(m-x+z-r)/2,(r-x+z-m)/2]))
 H=(L[0]+L[1])/2;G=(L[2]+L[3])/2;assert np.allclose(H[0],H[1]+H[2]);M=U[:,-1]>=0;up=M&(U[:,5]<U[:,4]);sel=np.random.default_rng(42).integers(C,size=(10000,C))
 print('sec,err',k+1,a['elapsed'],v[:,20:25].max(0))
 for name,J in [('full',y>=0),('mapped',M),('up_both',up&(U[:,7]>U[:,6])),('up_drop1',up&(B-N>=.01))]:
  n=np.bincount(y[J],minlength=C)[sel].sum(1);ok=n>0
  for key,x in zip(['axis','name','rest','null_rest','net','oracle'],[*H,G[2],H[2]-G[2],v[:,:4].max(1)]):
   z=np.bincount(y[J],100*x[J],minlength=C);lo,hi=np.percentile(z[sel].sum(1)[ok]/n[ok],[2.5,97.5]);rows.append([k+1,name,key,J.sum(),z.sum()/J.sum(),lo,hi])
   if name=='up_both' or (key=='oracle' and name=='full'):print(name,key,J.sum(),np.round(rows[-1][4:],4))
with P('effects1031.csv').open('w',newline='')as h:
 w=csv.writer(h);w.writerow('split group effect n estimate lo hi'.split());w.writerows(rows)
