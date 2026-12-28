from audit import *
from access import get,remote
from time import sleep
rows=[['split','k','mean','sd','min','max','delta_full_cos','lo','hi','wins','classes','up','down']];seeds=[['split','k','seed','ap']]
for k in [1,0]:
 path=f'/kaggle/working/rank288a/{k}/';f=A/f'rand{k}.npz';j=A/f'doneR{k}.json'
 for _ in range(36):
  if j.exists() and f.exists():break
  log=remote(f"print(Path('{path}rand296.log').read_text()[-650:])");print(k,log.strip().splitlines()[-1],flush=True)
  if 'Error' in log or 'Traceback' in log:raise RuntimeError(log)
  if 'done' in log:get(path+'rand296.npz',f);get(path+'done296r.json',j);break
  sleep(25)
 m,y,X=read(A.parent/'P288/rank288a'/str(k));v=np.load(f);w=np.load(A/f'cos{k}.npz');assert np.array_equal(y,v['y']) and np.array_equal(y,w['y'])
 a=dict(zip(v['tags'],v['x'].T.astype('f8')*100));s=json.loads(j.read_text());assert len(a)==26
 assert np.max(abs(a['dot5_42']-X[:,list(m['scores']).index('sketch')]))<1e-4
 base=w['x'][:,list(w['tags']).index('cos')].astype('f8')*100
 for n in [4,8,16,32,64]:
  u=np.array([a[f'rand{n}_{i}'] for i in range(42,47)]);ap=u.mean(1)
  for i,z in enumerate(ap,42):
   assert abs(z-s['scores'][f'rand{n}_{i}'])<1.e-7;seeds.append([k+1,n,i,z])
  rows.append([k+1,n,ap.mean(),ap.std(ddof=1),ap.min(),ap.max(),*ci(u.mean(0)-base,y)]);print(k+1,n,np.round(rows[-1][2:9],4),flush=True)
 table(A/'random.csv',rows);table(A/'seeds.csv',seeds)
