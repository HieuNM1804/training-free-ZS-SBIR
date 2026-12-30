from pathlib import Path as P
import numpy as np,csv,hashlib,json
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['split','model','group','term','n','pct','lo','hi']]
for k in (0,1):
 a=np.load(f'p977{k}.npz');z=np.load(f'../P973/p973{k}.npz');y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert a['code']==sha('p977.py') and a['ref']==sha(f'../P974/p974c{k}.npz') and max(a['err'])<2e-5 and all(np.array_equal(a[i],z[i]) for i in ('idx','y'));print('checks',k,a['elapsed'],a['peak'],max(a['err']));wrong=y[:,None]!=np.arange(C)
 for j,name in enumerate(['DD','P376']):
  L=a['loss'][:,:,j];s=L.sum(2);ap=a['ap'][:,:,j];assert np.allclose(s+ap,(ap>0).astype(float)) and np.all(L[:,~wrong]==0)
  def select(v):
   v=np.where(wrong,v,-np.inf);mask=v==v.max(2,keepdims=True);return (mask*L).sum(2)/mask.sum(2)
  d={key:select(a[key][:,:,j]) for key in ['mass','top','normtop']};p=a['prev'][:,None,:]*wrong;d.update(prevalence=(L*p).sum(2)/p.sum(2),majority=select(p),oracle=L.max(2));
  for group,q in [('all',np.ones(len(y),bool)),('hard',z['hard'])]:
   def emit(key,h,v=s):
    B=lambda t:np.bincount(y[q],t[:,q].mean(0),minlength=C);u=B(h)*100;b=B(v);num=u[sel].sum(1);den=b[sel].sum(1);row=[k+1,name,group,key,q.sum(),u.sum()/b.sum(),*np.percentile(num[den>0]/den[den>0],[2.5,97.5])];rows.append(row)
    if name=='P376' or group=='all' and key in ['mass','vs_top']:print(k+1,name,group,key,np.round(row[5:],3))
   for key,v in d.items():emit(key,v)
   for key in ['top','normtop','prevalence','majority']:emit('vs_'+key,d['mass']-d[key]);
   emit('empty',ap==0,np.ones_like(ap));emit('attributable',s,np.ones_like(s))
with open('effects977.csv','w',newline='')as f:csv.writer(f).writerows(rows)
