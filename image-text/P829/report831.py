import csv,numpy as np,hashlib,json
from pathlib import Path
R=[['split','group','term','mean','lo','hi']]
for k in range(2):
 f=Path(f'../P376/{k}.npz');assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((f.parent/'manifest.json').read_text())['sha256'][f.name];p=np.load(f);r=p['ranks'];y=p['y'];n=int(y.max()+1);idx=np.random.default_rng(42).integers(n,size=(10000,n));v=np.diff(p['scores'][:,:2,::2].astype(float),axis=2)[:,:,0];d=np.sign(r[:,0]-r[:,2])[:,None]*np.sign(v);w=np.abs(v)
 for g,m in [('miss',(r>32).all(1)),('deep',(r>512).all(1)),('valid',p['w']>=0)]:
  def agg(x):
   t=np.bincount(y,weights=x*m);return np.r_[t.sum(),t[idx].sum(1)]
  def out(name,a):
   t=[k+1,g,name,a[0],*np.percentile(a[1:],[2.5,97.5])];R.append(t)
   if g=='miss':print(k+1,name,np.round(t[3:],3))
  def cross(i,j):return 100*agg(w[:,i]*d[:,j])/agg(w[:,i])
  a,b,c,e=[cross(i,j)for i,j in [(0,0),(0,1),(1,0),(1,1)]];s=(b-a+e-c)/2;weights=(c-a+e-b)/2;assert np.allclose(e-a,s+weights);out('all',a);out('200',e);out('change',e-a);out('weight',weights);out('direction',s)
  C=p['scores'][:,2,::2].astype(float);P=p['scores'][:,1,::2].astype(float);N=(200*C).round();assert abs(200*C-N).max()<1e-4 and np.array_equal(P==0,N==0)
  U=np.diff(P*N/200,axis=1).ravel();sign=np.sign(r[:,0]-r[:,2]);
  def move(x):return 50*sum(agg(w[:,i]*x)/agg(w[:,i])for i in (0,1))
  for tol in (0,2e-6):
   mid=sign*np.sign(U)*(abs(U)>tol);cut=move(mid-d[:,0]);den=move(d[:,1]-mid);assert np.allclose(s,cut+den)
   out('cut_ties_'+str(tol),cut);out('den_'+str(tol),den);out('cut_minus_den_'+str(tol),cut-den)
  out('disagree_pct',100*agg(np.sign(v[:,1])*np.sign(U)<0)/agg(y>=0))
with open('depth831.csv','w',newline='')as f:csv.writer(f).writerows(R)
