from pathlib import Path as P
import hashlib,json,numpy as np,csv
rows=[['split','metric','pct','lo','hi','nclass']]
for k in range(2):
 def read(d,s):
  p=P(f'../P{d}');f=p/f'{s}{k}.npz';assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((p/'sha256.json').read_text())[f.name];return np.load(f)
 a=read(984,'p984');b=read(945,'p946');t=read(977,'p977');v=read(980,'p980b');y=a['y'];src=b['sources'];C=len(set(y));assert all(np.array_equal(a[i],r[i])for r in (b,t,v)for i in ['idx','y']);sel=np.random.default_rng(42).integers(C,size=(10000,C))
 w=(y[:,None]==y)&(src[:,None]!=src);assert w.any(1).all() and src.min()>=0;w=w/w.sum(1,keepdims=True);D=a['parts'][:,:,3].astype(float);wrong=y[:,None]!=np.arange(C);assert not D[:,~wrong].any();rise=D>0;h=D.clip(min=0);z=rise[::-1];sw=w@z;gain=(z-sw)*h
 def emit(key,x,den=None):
  if den is None:den=np.ones_like(x)
  f=lambda val:np.bincount(y,val.mean(0),minlength=C);u=f(x)*100;d=f(den);num=u[sel].sum(1);de=d[sel].sum(1);assert min(de)>0;row=[k+1,key,u.sum()/d.sum(),*np.percentile(num/de,[2.5,97.5]),int(sum(u>0))];rows.append(row);print(*row[:2],np.round(row[2:],4))
 total=h.sum(2);emit('own',(h*z).sum(2),total);emit('swapped',(sw*h).sum(2),total);emit('gap',gain.sum(2),total);emit('fraction',rise.sum(2)/(C-1));emit('repeat',(rise&z).sum(2),z.sum(2));emit('total_inc',total);emit('total_net',D.sum(2));emit('ap_delta',t['ap'][:,:,1]-v['ap'][:,:,1]);emit('query_both',np.broadcast_to((rise&z).any(2),total.shape));np.savez_compressed(f'p985{k}.npz',idx=a['idx'],y=y,total=total,predicted=(h*z).sum(2),swapped=(h*sw).sum(2),count=w.astype(bool).sum(1))
with open('effects985.csv','w',newline='')as f:csv.writer(f).writerows(rows)
