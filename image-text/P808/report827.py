from pathlib import Path
import numpy as np,csv,hashlib
R=[['split','subset','score','classes','positive','negative','auc','lo','hi']]
for k in range(2):
 b,c,d=[np.load(f'p{j}{k}.npz') for j in [811,813,825]]
 for m,j in zip([b,c,d],[811,813,825]):
  assert m['code']==hashlib.sha256(Path(f'p{j}.py').read_bytes()).hexdigest() and all(np.array_equal(m[t],b[t])for t in ['y','ids','src','proof'])
 y=b['y'].repeat(2);top=c['checks'][:,:64].reshape(-1,2,32);dis=32-(top[:,0,:,None]==top[:,1,None,:]).any(-1).sum(1);a=b['detail'];p=1-a[:,[8,11]].ravel();assert np.allclose(top[:,1,0],a[:,6:8].ravel()) and p.min()>=0 and p.max()<=1
 name,ent,hit,don=d['detail'][:,4:].T;assert np.array_equal(hit,(top[:,1]==name[:,None]).any(1));assert np.array_equal(ent,(1-hit)*don)
 for lab,m in [('valid',name>=0),('absent',(name>=0)&(hit==0)),('paired',hit!=don)]:
  L=[];pos=neg=0
  for u in np.unique(y):
   i=np.flatnonzero(m&(y==u)&(ent==1));t=np.flatnonzero(m&(y==u)&(ent==0));
   if not len(i)*len(t):continue
   pos+=len(i);neg+=len(t);cmp=lambda x:x[i]-x[i^1]if lab=='paired'else x[i,None]-x[t];L.append([(np.sign(cmp(x)).mean()+1)/2 for x in [p,dis]])
  v=np.array(L);idx=np.random.default_rng(42).integers(len(L),size=(10000,len(L)))
  for n,x in zip(['uncertain','disagree','diff'],[v[:,0],v[:,1],v[:,1]-v[:,0]]):
   r=[k+1,lab,n,len(L),pos,neg,x.mean(),*np.percentile(x[idx].mean(1),[2.5,97.5])];R.append(r);print(*r[:6],np.round(r[6:],4))
with open('predict827.csv','w',newline='')as f:csv.writer(f).writerows(R)
