from pathlib import Path as P
import numpy as np,csv,hashlib,json
rows=[['split','group','quantity','n','pct','lo','hi','classes_positive']]
for k in (0,1):
 def load(i,s):
  p=P(f'../P{i}');f=p/f'{s}{k}.npz';assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((p/'sha256.json').read_text())[f.name];return np.load(f)
 a=load(977,'p977');b=load(980,'p980b');c=load(982,'p982');d=load(945,'p946');assert all(np.array_equal(a[h],f[h])for h in ('idx','y')for f in (b,c,d));y=a['y'];src=d['sources'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));s=(y[:,None]==y)&(src[:,None]!=src);w=s/s.sum(1,keepdims=True);T=a['loss'][:,:,1];V=b['loss'][:,:,1];q=(a['ap'][:,:,1]>0)&(b['ap'][:,:,1]>0);D=T-V;H=D.clip(min=0);J=(-D).clip(min=0);assert np.allclose((H-J).sum(2)[q],(b['ap'][:,:,1]-a['ap'][:,:,1])[q]);x=c['text'];v=c['visual'][0];R=H[::-1];u=(R==R.max(2,keepdims=True))&(y[:,None]!=np.arange(C));r=u/u.sum(2,keepdims=True);z=w@x
 for group,m in [('eligible',q),('repeat',q&q[::-1]&(R.sum(2)>0))]:
  def emit(key,num,den=np.ones_like(q)):
   B=lambda t:np.bincount(y,(m*t).sum(0),minlength=C);g=B(num)*100;f=B(den);n=g[sel].sum(1);h=f[sel].sum(1);row=[k+1,group,key,m.sum(),g.sum()/f.sum(),*np.percentile(n[h>0]/h[h>0],[2.5,97.5]),sum(g>0)];rows.append(row);print(k+1,group,key,round(row[3]),np.round(row[4:7],3))
  emit('increase',H.sum(2));emit('recovered',J.sum(2));emit('total',D.sum(2))
  for key,p in [('text',x),('visual',v),('swap',z),('repeat',r),('vs_visual',x-v),('vs_swap',x-z)]:emit(key,(p*H).sum(2),H.sum(2))
 np.savez_compressed(f'p983{k}.npz',idx=a['idx'],y=y,inc=H.sum(2),dec=J.sum(2),valid=q,parts=np.stack([(p*H).sum(2)for p in (x,v,z,r)]))
with open('effects983.csv','w',newline='')as f:csv.writer(f).writerows(rows)
