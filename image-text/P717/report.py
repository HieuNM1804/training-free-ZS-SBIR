from audit import *
rows=[['split','method','query','photo','map','hits','base','gain','lo','hi','wins','nclass','gain_hits']]; cc=[['split','method','vs','gain','lo','hi','wins','nclass','gain_hits']]
for i in (0,1):
 z=np.load(f'p717{i}.npz');o=np.load(f'../P630/d630{i}.npz');y=z['y'];s=z['scores'].astype('f8');names=z['names'].tolist();s[:,0,:]*=100
 assert np.array_equal(z['idx'],o['idx']) and np.array_equal(y,o['y']) and len(y)==[1000,840][i] and (np.unique(y,return_counts=True)[1]==40).all()
 print(i,'checks',z['checks'],'replay max',abs(s[:,0,:3]-100*o['scores'][:,0,:3]).max(0),'bank',z['bank']);assert str(z['bank'])==sha(Path('ids.npz'))
 def get(key):return s[:,:,names.index(key)]
 for j,n in enumerate(names):
  if '/' not in n: print(i,n,s[:,0,j].mean());continue
  m,q,p=n.split('/');x=s[:,:,j];r=m+'/0short/'+p[0]+'short';d=x-get(r);u=[i+1,m,q,p,*x.mean(0),r,*ci(d[:,0],y)[:5],d[:,1].mean()];rows.append(u)
  if q[0]=='0':print(i,n,np.round([*u[4:6],*u[7:10],u[-1]],3))
 for m in ['b1','dot']:
  for b in ('short','shuffle','generic','sketch','photo','mean6'):
   a=get(m+'/0specific/6specific');j={'sketch':'0specific/6short','photo':'0short/6specific'}.get(b,'0'+b+'/6'+b)
   if b=='mean6':d=np.mean([get(f'{m}/{k}specific/6specific')-get(f'{m}/{k}short/6short') for k in range(6)],0)
   else:d=a-get(m+'/'+j)
   cc.append([i+1,m,b,*ci(d[:,0],y)[:5],d[:,1].mean()])
   if b in ['mean6','shuffle']:print(m,b,np.round(cc[-1][3:],3))
table(A/'scores.csv',rows);table(A/'comparisons.csv',cc)
