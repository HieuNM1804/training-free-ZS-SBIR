from pathlib import Path
import numpy as np,csv
from scipy.optimize import linprog
D=Path(__file__).resolve().parent
rows=list(csv.DictReader((D/'summary.csv').open()))
for i in (1,2):
 a=np.load(D.parent/f'P1111/words{i}.npz');K=np.flatnonzero(a['w']>=0);good=np.flatnonzero(np.isin(a['y'],K));y=np.searchsorted(K,a['y'][good]);s=a['sketch'][good,2][:,K].astype(float);p=a['photo'][a['src'][good]][:,K];c=len(K);eye=np.eye(c);right=s.argmax(1)==y;failed=(~right)&(p.argmax(1)==y)
 def constraints(ids):
  ids=np.asarray(ids);A=(eye[None,:,:]-eye[y[ids],None,:]).reshape(-1,c);r=(s[ids,y[ids],None]-s[ids]).ravel();nonzero=(A!=0).any(1);return A[nonzero],r[nonzero]
 A,b=constraints(np.flatnonzero(right));count=0
 for j in np.flatnonzero(failed):
  B,d=constraints([j]);sol=linprog(np.zeros(c),A_ub=np.vstack((A,B)),b_ub=np.r_[b,d],bounds=[(0.,0.)]+[(None,None)]*(c-1),method='highs',options={'primal_feasibility_tolerance':1.e-9})
  assert sol.status in (0,2),sol.message
  count+=sol.status==2
 row=next(r for r in rows if int(r['split'])==i and float(r['slack'])==0);assert int(row['via_paths'])==count and int(row['photo_only'])==failed.sum();print(i,'infeasible even allowing ties',count,'/',int(failed.sum()))
