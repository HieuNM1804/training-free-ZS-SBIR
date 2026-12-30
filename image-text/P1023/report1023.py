from pathlib import Path as P
import numpy as np,csv,json,hashlib
rows=[];srcfiles={};parts=[]
def load(f):
 srcfiles[f]=hashlib.sha256(P(f).read_bytes()).hexdigest();return np.load(f)
def dif(x,z):
 n=np.bincount(z)[z];m=np.bincount(z,x)[z]/n
 return n,m,np.bincount(z,x*x)[z]+n*(x*x-2*x*m)
for k,C in enumerate((25,21)):
 a=load(f'../P1014/p1014{k}.npz');b=load(f'../P609/assess609v{k}.npz');meta=load(f'../P609/score609{k}.npz');h=load(f'../P376/{k}.npz');y=a['y'];z=b['src'];X=a['O'];S=h['scores'][:,k,:].astype(float)
 assert all(np.array_equal(y,u['y']) for u in [b,h]) and all(str(meta[t])==str(a[t]) for t in ['psha','qsha'])
 assert np.all(z>=0) and len(np.unique(np.c_[z,y],axis=0))==len(np.unique(z))==C*100 and len(y)==[14179,12694][k]
 sel=np.random.default_rng(42).integers(C,size=(10000,C))
 for name,x in [('P376',X[:,0]),('remain05',1-X[:,2]),('remain2',1-X[:,8]),('DD',S[:,0]),('native',S[:,1]),('N49-DD',S[:,2]-S[:,0])]:
  nc,mc,dc=dif(x,y);ns,ms,ds=dif(x,z);ok=ns>1
  A=(mc-x.mean())**2;B=(ms-mc)**2;D=(x-ms)**2;v=x.var();assert abs((A+B+D).mean()-v)<1e-10
  W=ds/(2*(ns-1).clip(min=1));F=(dc-ds)/(2*(nc-ns));assert min(W.min(),F.min())>=-1e-9
  nv=np.bincount(y[ok],minlength=C);u=np.bincount(y[ok],W[ok],minlength=C);l=np.bincount(y[ok],F[ok],minlength=C)
  assert (l>0).all();ci=np.percentile(u[sel].sum(1)/l[sel].sum(1),[2.5,97.5])
  row=[k+1,name,len(y),int(ok.sum()),x.mean(),x.std(),A.mean()/v,B.mean()/v,D.mean()/v,W[ok].mean(),F[ok].mean(),u.sum()/l.sum(),*ci];rows.append(row)
  print(k+1,name,round(x.mean(),5),'nested, pair ratio & CI',np.round([*row[6:9],*row[11:]],4))
  for j in range(C):parts.append([k+1,name,j,nv[j],u[j],l[j]])
  gen=np.random.default_rng(42)
  for i in gen.choice(np.where(ok)[0],size=50,replace=False):
   S=(z==z[i])&(np.arange(len(x))!=i);T=(y==y[i])&(z!=z[i]);assert abs(.5*((x[i]-x[S])**2).mean()-W[i])<1e-10 and abs(.5*((x[i]-x[T])**2).mean()-F[i])<1e-10
for filename,records,header in [('effects1023',rows,'split metric n paired mean std class source drawing sibling other ratio lower upper'),('classes1023',parts,'split metric class n within_sum other_sum')]:
 with P(filename+'.csv').open('w',newline='') as h:
  writer=csv.writer(h);writer.writerow(header.split());writer.writerows(records)
P('inputs.json').write_text(json.dumps(srcfiles,indent=2))
