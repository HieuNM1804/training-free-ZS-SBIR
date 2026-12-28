from pathlib import Path
import numpy as np, hashlib, json, csv,sys
A=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
 m=json.loads((p/'done.json').read_text()); files=sorted(p.glob('[0-9][0-9].npz'))
 if (p/'checksums.json').exists():
  files=[]
  for f,s in json.loads((p/'checksums.json').read_text()):
   assert sha(p/f)==s;files.append(p/f)
 xs=[];ys=[]
 for f in files:
  with np.load(f) as z:xs.append(z['x']);ys.append(z['y'])
 y=np.concatenate(ys); x=np.concatenate(xs).astype('f8')*100
 assert len(x)==len(y)==m['nq'] and np.isfinite(x).all()
 return m,y,x

def ci(d,y):
 _,yy=np.unique(y,return_inverse=True);n=np.bincount(yy);c=len(n)
 v=np.bincount(yy,d);b=np.random.default_rng(42).integers(c,size=(10000,c))
 return [d.mean(),*np.percentile(v[b].sum(1)/n[b].sum(1),[2.5,97.5]),int((v>0).sum()),c,np.maximum(d,0).mean(),np.minimum(d,0).mean()]

def load(p,k,old):
 m,y,x=read(p/str(k));checks=[]
 for r,i,j in old:
  mk,yk,xk=read(r/str(k)); assert all(m[f]==mk[f] for f in ['model','gallery','qsha','psha','names','nq','n']) and np.array_equal(y,yk)
  err=x[:,i,0]-xk[:,j,0];checks.append([r.name,err.mean(0).tolist(),abs(err).max(0).tolist()]);print(k, r.name, 'mean/max',np.round(err.mean(0),5),np.round(abs(err).max(0),3))
 return m,y,x,checks

def table(p,rows):
 with open(p,'w',newline='',encoding='utf8') as f:csv.writer(f).writerows(rows)




