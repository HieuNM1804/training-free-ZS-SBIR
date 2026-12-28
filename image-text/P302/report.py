from audit import *
import time
from access import remote,get
rows=[['split','group','n','DD','top1','oracle','cross','shuffled','repeat_winner','delta','lo','hi']]
for k in [0,1]:
 d=A/f'{k}.npz';p=f'/kaggle/working/rank288a/{k}/transfer302'
 if not d.exists():
  for j in range(50):
   log=remote(f"print(Path('{p}.log').read_text()[-500:])");print(log,flush=True)
   if 'done' in log or 'Error' in log:break
   time.sleep(6)
  assert 'done' in log;get(p+'.npz',d)
 z=np.load(d);y=z['y'];x=z['x'].astype('f8').mean(0)*100;r=np.load(A.parent/'P289'/str(k)/'rank289.npz')['q'];check=np.load(A.parent/'P301'/f'{k}.npz');assert np.array_equal(y,check['y']) and len(y)==[14179,12694][k];print(np.bincount(z['group']),np.round(z['x'].mean(1)*100,2));assert (x[:,2]+1e-4>=x[:,3]).all()
 for tag,m in [('all',np.ones(len(y),bool)),('hit',(r>0)&(r<=32)),('miss',r>32),('tail',r>512),('missing',r<0)]:
  row=[k+1,tag,int(sum(m)),*x[m].mean(0),*ci(x[m,3]-x[m,0],y[m])[:3]];print(tag,np.round(row[2:],2));rows.append(row)
table(A/'transfer.csv',rows)
