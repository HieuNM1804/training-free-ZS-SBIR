from pathlib import Path
import csv,numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
D=Path(__file__).resolve().parent;rows=[]
for i in range(2):
 a=np.load(D.parent/f'P1111/words{i+1}.npz');w=a['w'];y=a['y'];p=a['src'];assert (a['gy'][p]==y).all() and len(np.unique(p))==len(p)
 ok=w[y]>=0;V=a['sketch'];F=a['photo'][p];u=np.load(D.parent/f'P1028/p1028{i}.npz');idx=a['idx'];assert (u['y'][idx]==y).all();r=u['out'][idx,4];N=len(y);j=np.arange(N);C=len(w);M=(w[None,:]>=0)&(y[:,None]!=np.arange(C));W=np.random.default_rng(42).multinomial(C,[1/C]*C,10000)
 def rival(X):return np.argmax(np.where(M,X,-np.inf),1)
 def win(X,k):return 50+50*np.sign(X[j,y]-X[j,k])
 import zipfile,io,json,hashlib
 with zipfile.ZipFile(D.parent/f'P1108/ph1108a-{i+1}.zip')as z:
  h=f'split{i+1}/{N:05}';v=z.read(h+'.npz');assert hashlib.sha256(v).hexdigest()==json.loads(z.read(h+'.json'))['sha'];b=dict(np.load(io.BytesIO(v)))
 for key in ['src','idx','y']:np.testing.assert_array_equal(a[key],b[key])
 assert b['modes'][3]=='P376';ap=b['ap'][:,3,2*i].astype(float)*100
 X=V[:,2];q=win(X,rival(X));u=win(F,rival(F));assert not ((q[ok]==50)|(u[ok]==50)).any()
 X=X.astype(float);bad=np.where(ok&(q==0)&(u==100))[0];good=np.where(ok&(q==100))[0]
 A,B=y[bad],y[good];L=100-ap[bad];K=np.where(w>=0)[0]
 harm=X[bad[:,None],B[None,:]]-X[bad,A,None]-(X[good,B][None,:]-X[good[None,:],A[:,None]])
 assert harm.shape==(len(bad),len(good))
 m=np.full((C,C),np.inf)
 for k in K:
  sel=good[B==k];assert len(sel);m[k,K]=(X[sel,k,None]-X[np.ix_(sel,K)]).min(0)
 assert (m>=0).all()
 dist=m.copy()
 for k in K:dist=np.minimum(dist,dist[:,k,None]+dist[None,k,:])
 gap=X[np.ix_(bad,K)]-X[bad,A,None];bound=dist[K[None,:],A[:,None]]
 for eps in (0.,.001):
  G=harm>eps;count=G.sum(axis=1);blocked=count>0;paths=(gap-bound>eps).any(1)
  assert not (blocked&~paths).any()
  assert np.array_equal(blocked,(gap-m[K[None,:],A[:,None]]>eps).any(1))
  r=maximum_bipartite_matching(csr_matrix(G),perm_type='column');u=np.flatnonzero(r>=0);z=r[u]
  assert len(set(z))==len(z) and G[u,z].all()
  for q0,p0 in zip(bad[u],good[z]):
   k0,l0=y[q0],y[p0];assert k0!=l0 and X[q0,l0]-X[q0,k0]>X[p0,l0]-X[p0,k0]+eps
  row=[i+1,eps,len(bad),len(good),blocked.sum(),(count>=2).sum(),len(u),paths.sum(),100*L[blocked].sum()/L.sum(),100*L[paths].sum()/L.sum(),100*len(u)/len(bad),int((np.bincount(A[blocked])>0).sum())];print(row[:8],np.round(row[8:],3));rows.append(row)
with (D/'summary.csv').open('w',newline='')as f:
 t=csv.writer(f);t.writerow('split slack photo_only correct witness multi matched via_paths direct_loss_pct path_loss_pct match_pct n_classes'.split());t.writerows(rows)
