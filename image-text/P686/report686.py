from audit import *
from itertools import product,combinations_with_replacement
src=(A/'p686.py').read_text();exec(src[src.index('def bounds'):src.index('old=[]')]);tested=0
for n in range(2,9):
 for cells in combinations_with_replacement(range(3),n):
  cell=np.array(cells);pool={}
  for seq in product([False,True],repeat=n):
   if not any(seq) or all(seq):continue
   b=np.array(seq);p=cell[b];q=cell[~b];key=tuple(p)
   a=np.cumsum(b);u=np.cumsum(a*b/np.arange(1,n+1))/a.clip(1)
   pool.setdefault(key,[]).append(u)
  for key,vs in pool.items():
   p=np.array(key);q=np.repeat(range(3),np.bincount(cell,minlength=3)-np.bincount(p,minlength=3));t=np.array(vs);r=np.stack([t.min(0),t.max(0)],1)
   for m in range(1,n+1):assert np.allclose(bounds(p,q,m),r[m-1],rtol=0,atol=1e-12);tested+=1
print('exhaustive',tested)
rows=[['ext','cut','group','quantity','mean','lo','hi','wins','n','gross_up','gross_down']]
for k in range(2):
 z=np.load(A/f'p686{k}.npz');p=np.load(A.parent/'P683'/f'p685{k}.npz');v=z['v'];y=z['y'];a=z['ap'];sat=z['sat'];assert np.array_equal(y,p['y']) and np.array_equal(z['idx'],p['idx']) and abs(a-p['v'][:,:2]).max()<1.e-10
 print('ext',k+1,'count above max anchors',sat[:,:,:2].mean(0),'fraction queries saturated',((sat[:,:,0]>=200)&(sat[:,:,1]>0)).mean(0));print('replay',abs(a-p['v'][:,:2]).max());assert np.isfinite(v).all()
 for j,h in enumerate(['all','200']):
  r=v[:,: ,j];lb=r[:,3,0]-r[:,2,1];ub=r[:,3,1]-r[:,2,0];assert (lb<=ub+1e-12).all()
  for name,g in [('all',np.ones(len(y),bool)),('both',a[:,:,1].min(1)>0)]:
   for label,x in [('low',lb),('high',ub),('width',ub-lb),('DD_width',r[:,0,1]-r[:,0,0]),('FP_width',r[:,1,1]-r[:,1,0])]:
    l=[k+1,h,name,label,*ci(x*100*g,y)];rows.append(l)
    if j==k and name=='all':print(label,np.round(l[4:7],3))
table(A/'results686.csv',rows)
