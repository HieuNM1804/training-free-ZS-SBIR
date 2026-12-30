from pathlib import Path as P
import numpy as np,hashlib,json,csv
rows=[['ext','group','term','value','lo','hi','classes_positive']]
for k in (0,1):
 def read(n,code):
  p=P(f'../P{n}');f=p/f'p{code}{k}.npz';assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((p/'sha256.json').read_text())[f.name];return np.load(f)
 a=read(994,994);b=read(984,984);c=read(945,946);y=a['y'];s=c['sources'];C=len(set(y));assert all(np.array_equal(a[i],t[i])for i in ('idx','y')for t in (b,c));sel=np.random.default_rng(42).integers(C,size=(10000,C));D=b['parts'].astype(float);z=D[::-1,:,3]>0;w=(y[:,None]==y)&(s[:,None]!=s);assert w.any(1).all();sw=(w/w.sum(1,keepdims=True))@z;ctrl=z-sw-(z-sw).sum(2,keepdims=True)/(C-1);out={}
 for lab,m,ref in [('selected',z,a['delta_sel']),('adjusted',ctrl,a['T_interaction']-a['V_interaction'])]:
  X=(D[:,:,:3]*m[:,:,None,:]).sum(-1);out[lab]=X;err=abs(X.sum(2)-ref).max();print('replay',k,lab,err);assert err<1e-5
  def emit(term,v,d=np.ones_like(ref)):
   B=lambda t:np.bincount(y,t.mean(0),minlength=C);u=B(v)*100;n=B(d);h=n[sel].sum(1);assert (h>0).all();row=[k+1,lab,term,u.sum()/n.sum(),*np.percentile(u[sel].sum(1)/h,[2.5,97.5]),sum(u>0)];rows.append(row);print(*row[:3],np.round(row[3:],5))
  for i,term in enumerate(['order','weight','turnover']):emit(term,X[:,:,i]);
  emit('net',ref);emit('order_share',X[:,:,0],ref);emit('above_half',X[:,:,0]-.5*ref)
 np.savez_compressed(f'p995{k}.npz',idx=a['idx'],y=y,**out)
with open('effects995.csv','w',newline='')as f:csv.writer(f).writerows(rows)
