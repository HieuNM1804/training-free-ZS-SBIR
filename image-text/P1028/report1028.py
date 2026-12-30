from pathlib import Path as P
import numpy as np,hashlib,csv,json
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[];checks=[]
for k,C in enumerate([25,21]):
 a=np.load(f'p1028{k}.npz');p=np.load(f'../P376/{k}.npz');old=np.load(f'../P403/{k}.npz');y=a['y'];X=a['out'];n=len(y);I=old['idx'];B,A,R,N,d,r,m0,m1,w=X.T
 assert n==[14179,12694][k] and np.array_equal(y,p['y']) and np.array_equal(w,p['w']) and np.array_equal(a['idx'],np.arange(n)) and np.isfinite(X).all()
 assert str(a['code'])==sha('p1028.py') and str(a['ref'])==sha(f'../P1014/p1014{k}.npz') and max(a['err'])<1e-5
 check=[k+1,float(a['elapsed']),float(max(a['err'])),int((X[:,4:6]!=p['ranks'][:,[0,2]]).sum()),float(abs(X[I,:4]-old['scores'][:,k,[0,1,3,2]]).max()),float(abs(X[I,6:8]-old['mass']).max())];print('check',check);checks.append(check)
 sel=np.random.default_rng(42).integers(C,size=(10000,C));M=w>=0;U=r<d;H=N<B;F=m1>m0;name=.5*(A-B+N-R);rest=.5*(R-B+N-A);assert np.allclose(name+rest,N-B)
 for group,J in [('mapped',M),('up',U),('same',M&(d==r)),('up_AP_down',U&H),('up_mass_up',U&F),('P403',np.isin(np.arange(n),I))]:
  den=np.bincount(y[J],minlength=C);ns=den[sel].sum(1);z=ns>0;print(group,J.sum(),int((J&H).sum()),int((J&F).sum()))
  for t,x in [('AP',N-B),('name',name),('other',rest),('mass_up',F),('AP_down',H),('name_only',A-B),('other_only',R-B)]:
   v=np.bincount(y[J],100*x[J],minlength=C);score=v.sum()/J.sum();lo,hi=np.percentile(v[sel].sum(1)[z]/ns[z],[2.5,97.5]);rows.append([k+1,group,t,int(J.sum()),score,lo,hi,v.sum()/n]);
   if group in ('up_AP_down','up_mass_up','P403') and t in ('AP','name','other','mass_up'):print(t,*np.round(rows[-1][4:],5))
with open('results.csv','w',newline='')as h:
 wr=csv.writer(h);wr.writerow('split group measure n mean lo hi contribution'.split());wr.writerows(rows)
P('checks.json').write_text(json.dumps(checks,indent=2))
