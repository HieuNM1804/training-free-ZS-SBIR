from audit import *
import csv
R=[['split','bank','subset','same_top1','n','nall','mean_change','contribution','lo','hi']]
for k in range(2):
 z=np.load(f'p721{k}.npz');f=np.load(f'fresh{k}.npz');y=z['y'];q=z['q'];p=z['p'];a=z['ap'].astype('f8')*100;w=list(json.loads(Path('freeze.json').read_text())['prompts']);C=[s.replace('_',' ')for s in f['classes']];target=np.array([C[j] in w for j in y]);
 for j in [2,3]:
  for label,m in [('all',y>=0),('edited',target),('others',~target)]:
   d=(a[m,j]-a[m,0]);same=q[m,0]==q[m,j];pieces=[]
   for b in [True,False]:
    ix=same==b;v=ci(d*ix,y[m]);pieces.append(v[0]);R.append([k+1,z['names'][j],label,b,int(ix.sum()),int(m.sum()),d[ix].mean() if ix.any()else None,*v[:3]])
    if j==3:print(k+1,label,b,ix.sum(),len(d),np.round(v[:3],3))
   assert abs(sum(pieces)-d.mean())<1e-7
 for j,name in enumerate(w):
  if name not in C or name not in ['harp','butterfly','sword','wheelchair','horse']:continue
  m=y==C.index(name);i=z['names'].tolist().index('own'+str(j));print(name,(q[m,i]==q[m,0]).sum(),m.sum(), np.round(a[m][:,[0,i]].mean(0),3))
 print('remaining',f['overlap'],f['sources'],f['missing'],len(y)); print('names',z['names'][:10]);
table(A/'same_top1.csv',R)
