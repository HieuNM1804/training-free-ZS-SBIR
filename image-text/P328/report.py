from audit import *
from itertools import permutations
rows=[['split','group','n','DD','project','mass0','mass1','loss','mass','lo','hi','within','wlo','whi','other','olo','ohi','excess_half','elo','ehi','side0','side1']]
for k in (0,1):
 a=np.load(A/f'{k}mass328.npz');s=np.load(A.parent/f'P291/source{k}.npz');b=np.load(A.parent/f'P302/{k}.npz');y=a['y'];x=a['x'].astype('f8')*100;names=json.loads((A/f'{k}encoded.json').read_text())['names'];w=np.load(A.parent/f'P301/{k}.npz')['w'];assert np.array_equal(y,b['y']) and np.array_equal(y,s['y']) and np.array_equal(a['group'],b['group']);err=abs(x[:,:,0]-100*b['x'][:,:,0].astype('f8'));print('DD drift',err.max());assert err.max()<1.e-4 and np.isfinite(x).all()
 val=np.zeros((*x.shape[:2],3))
 for order in permutations(range(3)):
  j=0
  for i in order:
   h=j|(1<<i);val[:,:,i]+=(x[:,:,j]-x[:,:,h])/6;j=h
 loss=x[:,:,0]-x[:,:,7];assert np.allclose(val.sum(2),loss)
 for tag,g in [('all',y>=0),('missing',w[y]<0),('covered',w[y]>=0)]+[(name,y==i) for i,name in enumerate(names)]:
  by=y if tag in ['all','missing','covered'] else s['src'];stat=lambda v:ci(v.mean(0)[g],by[g])[:3];row=[k+1,tag,g.sum(),*x[:,g].mean((0,1))[[0,7,8,9]],loss[:,g].mean(),*stat(val[:,:,0]),*stat(val[:,:,1]),*stat(val[:,:,2]),*stat(val[:,:,0]-loss/2),*val[:,g,0].mean(1)];rows.append(row)
  if tag in ('all','missing','songbird','skyscraper','window'):print(k,tag,np.round(row[2:],3))
table(A/'effects.csv',rows)
