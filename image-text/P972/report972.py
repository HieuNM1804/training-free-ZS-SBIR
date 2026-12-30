from pathlib import Path as P
import numpy as np,hashlib,json,csv
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rows=[['ext','stat','value','lo','hi','n']]
for k in range(2):
 def read(d,i):
  p=P(f'../P{d}');f=p/f'p{i}{k}.npz';assert json.loads((p/'sha256.json').read_text())[f.name]==sha(f);return np.load(f)
 a,b,c,x=read(933,936),read(937,937),read(937,938),read(964,968);idx=a['idx'];y=a['y'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));assert all(np.array_equal(y,t['y'])and np.array_equal(idx,t['idx'])for t in [b,c,x]);A=np.column_stack([a['A'][:,0,7:],b['A'][:,0,7:],c['A'][:,0,6:]]).astype(float)*100;M=x['rows'][:,0].astype(float)*100;print('baseline err',abs(a['A'][:,0,[3,5]]*100.-M[:,:2]).max());assert np.array_equal(a['A'][:,0,[3,5]],x['rows'][:,0,:2]);base=M[:,:2].max(1);m=M.max(1);p=np.maximum(base,A.max(1));best=np.maximum(m,p);hard=base<50;common=best<50
 def emit(key,d,v=np.ones(len(idx))):
  B=lambda t:np.bincount(y,t,minlength=C);u,w=B(d),B(v);z=u[sel].sum(1)/w[sel].sum(1);row=[k+1,key,u.sum()/w.sum(),*np.percentile(z,[2.5,97.5]),sum(v>0)];print(key,np.round(row[2:5],4));rows.append(row)
 for key,d in [('base',base),('mlp',m),('attn',p),('both',best),('add_m',best-p),('add_a',best-m),('hard_loss',hard*(100-base)),('hard_rest',hard*(100-best)),('common_loss',common*(100-best))]:emit(key,d)
 emit('common_fraction',common*(100-best),100-best)
 for key,f in [('both_bad',common),('only_m',(m>=50)&(p<50)),('only_a',(p>=50)&(m<50)),('both_ok',(p>=50)&(m>=50))]:print(key,sum(hard&f),sum(hard));emit(key,hard&f,hard)
 np.savez_compressed(f'p972{k}.npz',idx=idx,y=y,base=base,m=m,p=p,best=best,hard=hard)
with open('effects972.csv','w',newline='')as f:csv.writer(f).writerows(rows)
