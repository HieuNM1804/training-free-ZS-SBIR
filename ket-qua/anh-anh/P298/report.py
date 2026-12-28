from audit import *
from access import get,remote
import time
rows=[['split','subset','n','class1','class5','base','closed','shift','true','gain_closed','gain_true','fraction_true_closed1','oracle_gain_on_closed1','missed','moved_wrong','wrong_cost']]
for k in (0,1):
 f=A/f'{k}.npz';path=f'/kaggle/working/rank288a/{k}/'
 for _ in range(15):
  if f.exists():break
  log=remote(f"print(Path('{path}subset298.log').read_text()[-600:])");print(log,flush=True)
  if 'Error' in log:raise RuntimeError(log)
  if 'done' in log:get(path+'subset298.npz',f);break
  time.sleep(10)
 m,y,x=read(A.parent/'P288/rank288a'/str(k));b=x[:,0];v=np.load(f);assert np.array_equal(y,v['y']);closed,shift,target=v['x'].T.astype('f8')*100;g=target-b
 r=np.load(A.parent/'P289'/str(k)/'rank289.npz')['q'];a=v['rank'];c=a==1;d=a>0;wrong=~c&v['maps'][0];assert np.max(abs(target[c]-closed[c]))<1e-6
 t=np.load(A.parent/'P294'/f'{k}.npz');assert np.max(abs(target-t['x'][:,list(t['r']).index(32)]*100))<1e-4
 for nm,h in [('all',a==a),('covered',d),('miss32',r>32),('tail',r>512),('oov',~d)]:
  row=[k+1,nm,int(h.sum()),100*c[h].mean(),100*((a<=5)&d)[h].mean(),*[z[h].mean() for z in [b,closed,shift,target]],(closed-b)[h].sum()/len(y),g[h].sum()/len(y),g[h&c].sum()/max(1.e-6,g[h].sum()),g[h&c].sum()/len(y),g[h&~c].sum()/len(y),sum(h&wrong),(closed-b)[h&wrong].sum()/len(y)];print(nm,np.round(row[2:],3));rows.append(row)
 print('CI',ci(closed-b,y)[:3]);table(A/'results.csv',rows)
