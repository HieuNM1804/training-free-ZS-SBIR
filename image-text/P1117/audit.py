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
 blocked=(gap-bound>0).any(1);conf=bad[blocked];assert len(conf)==[89,82][i]
 pred=np.where(w[None,None,:]>=0,V,-np.inf).argmax(-1);hit=pred==y[:,None];assert np.array_equal(hit[ok,2],q[ok]==100)
 H=~hit.any(1);cons=(pred==pred[:,2:3]).all(1);rng=np.random.default_rng(42)
 for name,B in [('photo_only',bad),('conflict',conf)]:
  I=B[H[B]];S=I[cons[I]];J=I[np.bincount(y[I],minlength=C)[y[I]]>1];assert len(J)>0
  sim=np.zeros(10000);E=0
  for k in np.unique(y[J]):
   K=J[y[J]==k];T=pred[K];M=(T[:,0,None]==T[:,1,None])&(T[:,0,None]==T[None,:,2])&(T[None,:,2]==T[None,:,3]);assert np.array_equal(M.diagonal(),cons[K]);E+=M.sum()/len(T)
   sim+=M[np.arange(len(T)),rng.random((10000,len(T))).argsort(1)].sum(1)
  R=cons[J].sum();row=[i+1,name,len(B),len(I),len(S),len(J),int(R),round(E,4),round(100*(R-E)/len(J),4),(1+int((sim>=R).sum()))/10001,ap[S].mean(),(100-ap[S]).sum()/N,100*(100-ap[S]).sum()/(100-ap).sum()];print(row[:7],np.round(row[7:],4));rows.append(row)
  np.savez_compressed(D/f'{i+1}_{name}.npz',idx=idx[B],prediction=pred[B],truth=y[B],ap=ap[B],eligible=np.isin(B,J),perm=sim)
with (D/'summary.csv').open('w',newline='')as f:
 t=csv.writer(f);t.writerow('split group n all_wrong same_wrong eligible observed expected excess_pp p ap_same loss_points loss_pct'.split());t.writerows(rows)
