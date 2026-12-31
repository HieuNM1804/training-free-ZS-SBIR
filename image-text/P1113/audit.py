from pathlib import Path
import csv,numpy as np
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
 loss=100-ap;den=W@np.bincount(y,weights=loss,minlength=C)
 for lab,m in [('photo_only',ok&(q==0)&(u==100)),('both',ok&(q==100)&(u==100)),('sketch_only',ok&(q==100)&(u==0)),('neither',ok&(q==0)&(u==0)),('unmapped',~ok)]:
  t=np.bincount(y,weights=loss*m,minlength=C);ci=np.percentile(100*(W@t)/den,[2.5,97.5]);a0=[i+1,lab,m.sum(),ap[m].mean(),t.sum()/N,100*t.sum()/loss.sum(),*ci,(t.sum()-t.max())/(N-40)];rows.append(a0);print(lab,np.round(a0[2:],3))
 assert abs(sum(x[4] for x in rows[-5:])+ap.mean()-100)<1e-6
with (D/'summary.csv').open('w',newline='')as f:
 t=csv.writer(f);t.writerow('split group n AP loss_points pct lo hi min_loo'.split());t.writerows(rows)
