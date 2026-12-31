from pathlib import Path
import numpy as np,csv,hashlib
D=Path(__file__).resolve().parent
for i in (1,2):
 a=np.load(D.parent/f'P1111/words{i}.npz');x=np.load(D.parent/f'P1095/words{i}.npz');Y=a['y'];F=x['fold'];A=x['auc'].astype(float);w=a['w'];N=len(Y)
 keys=np.argsort(np.where(w>=0,a['sketch'][:,2],-np.inf),axis=1)[:,-2:]
 bad=(keys[:,1]!=Y)&(w[Y]>=0);r=keys[:,1];q=np.load(D/f'flip{i}.npz');ids=np.where(bad)[0];np.testing.assert_array_equal(a['idx'][ids],q['idx']);np.testing.assert_array_equal(r[ids],q['rival'])
 B=A[:,ids,r[ids]];np.testing.assert_array_equal((B.max(0)<50).astype(int)-(B.min(0)>50).astype(int),q['state'])
 t=np.load(D/f'control{i}.npz');con=[];ix=[];nwin=[]
 for n in ids:
  j=np.where((Y==Y[n])&(F==F[n])&(keys[:,1]==Y[n])&(keys[:,0]==r[n]))[0]
  if not len(j):continue
  ix.append(n);v=A[F[n],j,r[n]]-A[F[n],n,r[n]];con.append(v.mean(0))
  nwin.append(np.r_[(A[F[n],n,r[n],[14,29]]<50).astype(float),(A[F[n],j,r[n]][:,[14,29]]<50).mean(0)])
 np.testing.assert_array_equal(a['idx'][ix],t['strict_ids']);np.testing.assert_allclose(con,t['strict'],atol=1e-8)
 print(i,len(ids),len(ix),np.round(np.mean(nwin,axis=0)*100,2),'mean shift',np.mean(np.array(con)[:,29]-np.array(con)[:,14]))
