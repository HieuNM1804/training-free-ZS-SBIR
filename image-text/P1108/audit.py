from pathlib import Path
import csv,json,hashlib,zipfile,io,numpy as np
D=Path(__file__).resolve().parent
rows=[]
for s,n in [(1,1000),(2,840)]:
 def load(tag):
  with zipfile.ZipFile(D.parent/f'P{tag}/ph{tag}a-{s}.zip')as z:
   b=f'split{s}/{n:05}';blob=z.read(b+'.npz');assert hashlib.sha256(blob).hexdigest()==json.loads(z.read(b+'.json'))['sha']
   assert json.loads(z.read(f'split{s}/proof/result.json'))['passed']
   return dict(np.load(io.BytesIO(blob),allow_pickle=False))
 a=load(1108);b=load(1095);idx=a['idx'];y=a['y'];c=len(np.unique(y));assert (np.bincount(y)==40).all()
 assert hashlib.sha256(idx.astype('<i8').tobytes()).hexdigest()==json.loads((D/'locked_indices.json').read_bytes())[str(s)]
 for key in ['idx','src','y']:np.testing.assert_array_equal(a[key],b[key])
 err=abs(a['ap'][:,:4]-b['ap'][:,:4])*100;print('replay max, mean pp',err.max(),err.mean());assert err.max()<.05
 z=np.load(D.parent/f'P1054/derived{s-1}.npz');np.testing.assert_array_equal(z['y'][idx],y)
 m=dict(zip(a['modes'],a['ap'][:,:,2*s-2].astype(float).T*100));m['Z']=z['z'][idx].astype(float)
 W=np.random.default_rng(42).multinomial(c,np.ones(c)/c,10000)
 for name,x in m.items():
  delta=m['Query']-x;g=np.bincount(y,weights=delta)/40
  r=[s,name,len(y),x.mean(),delta.mean(),*np.quantile(W@g/c,[.025,.975]),int((g>0).sum())];rows.append(r);print(s,name,np.round(r[3:],4))
with (D/'summary.csv').open('w',newline='')as f:
 q=csv.writer(f);q.writerow('split name n mAP query_minus lo hi pos'.split());q.writerows(rows)
