from pathlib import Path
import json,numpy as np,csv,hashlib
R=[['split','subset','rule','n','empty','donor','self','diff','lo','hi']]
for k in (0,1):
 def get(d,p):
  f=Path('../P'+str(d))/p;m=f.parent/'manifest.json'
  if m.exists():assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads(m.read_text())[p]
  return np.load(f)
 z=get(808,f'p813{k}.npz');b=get(808,f'p825{k}.npz');l=get(302,f'{k}.npz');q=get(301,f'{k}.npz');assert all(np.array_equal(z[u],b[u])for u in ['src','ids','y','proof']);y=b['y'].repeat(2);n=y.max()+1;ix=np.random.default_rng(42).integers(n,size=(10000,n));ids=b['ids'].ravel();T=z['checks'][:,32:64].astype(int);ap=l['ap'].astype(float)*100;name,ent,hit,don=b['detail'][:,4:].T;assert np.array_equal(l['y'][ids],y) and np.array_equal(q['w'][y],name) and np.array_equal((T==name[:,None]).any(1),hit);A=ap[:,q['h'][ids],y[:,None]];assert np.allclose(np.take_along_axis(A[::-1],A.argmax(-1)[...,None],axis=2)[:,:,0],100*l['x'][:,ids,3],atol=.0001)
 def cross(i):
  a,t=T[i],T[i^1];v=[x[(x!=name[i])&~np.isin(x,u)]for x,u in [(a,t),(t,a)]];N=min(map(len,v));res=[]
  for x in v:
   h=ap[:,x[:N],y[i]];res.append([np.mean(h[::-1][np.arange(2),h.argmax(1)]),h[:,0].mean(),h.mean()] if N else [0.]*3)
  return N,res
 V=[cross(i) for i in range(len(y))];count=np.array([v[0]for v in V]);u=np.array([v[1]for v in V]);np.savez_compressed(f'word{k}.npz',n=count,u=u,y=y,ent=ent,hit=hit,don=don,name=name)
 assert np.array_equal(u[:,0],u[np.arange(len(y))^1,1]);assert np.array_equal(ent,(hit==0)&(don==1))
 for tag,m in [('enters',ent==1),('both_miss',(hit==0)&(don==0)&(name>=0)),('absent',(hit==0)&(name>=0)),('missing',name<0)]:
  for c,t in enumerate(['oracle_cross','first','mean']):
   d=u[:,1,c]-u[:,0,c];num=np.bincount(y,weights=d*m,minlength=n);den=np.bincount(y,weights=m,minlength=n);v=num[ix].sum(1);w=den[ix].sum(1);ci=np.percentile(v[w>0]/w[w>0],[2.5,97.5]);row=[k+1,tag,t,int(m.sum()),int((count[m]==0).sum()),u[m,1,c].mean(),u[m,0,c].mean(),d[m].mean(),*ci];R.append(row);print(*row[:5],np.round(row[5:],4))
with open('cross840.csv','w',newline='')as out:csv.writer(out).writerows(R)
