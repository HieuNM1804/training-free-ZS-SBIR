from pathlib import Path as P
import csv,numpy as np,hashlib,json
rows=[];manifest={};lines=[]
for k,C in enumerate((25,21)):
 f=P(f'../P1028/p1028{k}.npz');manifest[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest();a=np.load(f);y=a['y'];X=a['out'];B,A,R,N,d,r,m0,m1,w=X.T
 assert len(y)==[14179,12694][k] and np.isfinite(X).all() and a['code']==hashlib.sha256(P('../P1028/p1028.py').read_bytes()).hexdigest() and max(a['err'])<1e-5
 sel=np.random.default_rng(42).integers(C,size=(10000,C));U=(r<d)&(w>=0);F=m1>m0;name=.5*(A-B+N-R);rest=.5*(R-B+N-A);assert np.allclose(name+rest,N-B)
 for group,J in [('up_drop1',U&(N<=B-.01)),('up_mass',U&F)]:
  den=np.bincount(y[J],minlength=C);ns=den[sel].sum(1);z=ns>0;print(k+1,group,J.sum(),int((J&(N<=B-.01)).sum()),int((J&F).sum()))
  lossA=(B-A).clip(min=0);lossR=(B-R).clip(min=0)
  for t,x in [('AP',N-B),('name',name),('other',rest),('mass_up',F),('AP_down1',N<=B-.01),('name_only_loss',lossA),('other_only_loss',lossR),('excess',lossR-lossA),('net_gross_loss',(B-N).clip(min=0))]:
   v=np.bincount(y[J],100*x[J],minlength=C);score=v.sum()/J.sum();lo,hi=np.percentile(v[sel].sum(1)[z]/ns[z],[2.5,97.5]);rows.append([k+1,group,t,int(J.sum()),score,lo,hi,v.sum()/len(y)]);print(t,*np.round(rows[-1][4:7],4))
   lines.append(f'|{k+1}|{group}|{t}|{J.sum()}|{score:.4f} [{lo:.4f}, {hi:.4f}]|')
with open('results.csv','w',newline='')as h:
 wr=csv.writer(h);wr.writerow('split group measure n mean lo hi contribution'.split());wr.writerows(rows)
P('inputs.json').write_text(json.dumps(manifest,indent=2));P('table.md').write_text('\n'.join(lines)+'\n')
