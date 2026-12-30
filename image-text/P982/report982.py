from pathlib import Path as P
import numpy as np,csv,json,hashlib
rows=[['split','source','sample','rival','quantity','n','value','lo','hi']]
for k in range(2):
 def load(n,f):
  p=P('../P'+str(n));z=p/f'{f}{k}.npz';assert hashlib.sha256(z.read_bytes()).hexdigest()==json.loads((p/'sha256.json').read_text())[z.name];return np.load(z)
 t=load(977,'p977');v=load(980,'p980b');y=t['y'];C=len(set(y));assert all(np.array_equal(t[i],v[i])for i in ['idx','y']);sel=np.random.default_rng(42).integers(C,size=(10000,C));V=v['loss'][:,:,1];T=t['loss'][:,:,1];ok=v['loss'][::-1].sum(-1)>0
 def pick(s):
  a=np.where(y[:,None]!=np.arange(C),s,-np.inf);m=a==a.max(-1,keepdims=True);return m/m.sum(-1,keepdims=True)
 text=pick(t['mass'][:,:,1]);stats=[]
 for j,src in [(1,'N49F49'),(0,'native')]:
  visual=pick(v['loss'][::-1,:,j]);stats.append(visual)
  for name,q in [('valid',ok[:,:,j]),('common',ok.all(-1))]:
   def agg(x):
    b=np.bincount(y,weights=(x*q).sum(0),minlength=C);return np.r_[b.sum(),b[sel].sum(1)]
   n=agg(np.ones_like(q))
   def report(key,x):
    assert np.isfinite(x).all();row=[k+1,src,name,label,key,n[0],100*x[0],*np.percentile(x[1:]*100,[2.5,97.5])];rows.append(row)
    if name=='valid' and key in ['loss_change','relative_gap','overlap','change_diff']:print(*row[:2],label,key,np.round(row[6:],3))
   for label,p in [('visual',visual),('text',text)]:
    B=agg((p*V).sum(-1));A=agg((p*T).sum(-1));u=agg(V.sum(-1))-B;w=agg(T.sum(-1))-A
    report('baseline',B/n);report('loss_change',(A-B)/n);report('other_change',(w-u)/n);report('relative_gap',A/B-w/u)
   label='pair';report('change_diff',agg(((text-visual)*(T-V)).sum(-1))/n);report('overlap',agg((text*visual).sum(-1))/n)
 np.savez_compressed(f'p982{k}.npz',idx=t['idx'],y=y,valid=ok,text=text,visual=stats)
with open('effects982.csv','w',newline='')as f:csv.writer(f).writerows(rows)
