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
 ids=conf[~hit[conf].any(1)];assert len(ids)==[78,61][i]
 h=D.parent/'P1095';z=np.load(h/f'words{i+1}.npz');assert z['err'].max()<2.e-6
 for key in ('idx','src'):np.testing.assert_array_equal(z[key],a[key])
 with zipfile.ZipFile(h/f'ph1095a-{i+1}.zip')as arc:
  k=f'split{i+1}/{N:05}';f=arc.read(k+'.npz');assert hashlib.sha256(f).hexdigest()==json.loads(arc.read(k+'.json'))['sha'];raw=np.load(io.BytesIO(f));modes=raw['modes'];np.testing.assert_array_equal(raw['idx'],a['idx'])
 assert modes[:4].tolist()==['CLIP','FP','AR','P376'];rr=pred[ids,2];assert (y[ids]!=rr).all();Y=y[ids]
 mat=z['auc'].mean(0,dtype=float)[ids,rr];sums=np.zeros((C,len(modes)));np.add.at(sums,Y,mat)
 den=W@np.bincount(Y,minlength=C);bb=(W[den>0]@sums)/den[den>0,None];avg=mat.mean(0)
 def targets(t):return np.concatenate([t[...,4:]-t[...,k:k+1] for k in (1,3)]+[t[...,4:]-50],axis=-1)
 crit=np.percentile((targets(bb)-targets(avg)).max(1),97.5);lcb=(targets(avg)-crit).reshape(3,-1);best=4+avg[4:].argmax()
 for m,name in enumerate(modes):rows.append([i+1,len(ids),len(set(Y)),name,avg[m],*(lcb[:,m-4] if m>=4 else ['']*3)])
 print(i+1,len(ids),len(set(Y)),modes[best],avg[[1,3,best]],crit,lcb[:,best-4]);print(modes)
with (D/'summary.csv').open('w',newline='')as f:
 t=csv.writer(f);t.writerow('split n classes mode auc lo_vs_FP lo_vs_P376 lo_vs_50'.split());t.writerows(rows)
