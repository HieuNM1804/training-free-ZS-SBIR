from audit import *
from access import get,remote
import time
rows=[['split','variant','AP','delta','lo','hi','wins','C','pos','neg','added5','lost5','added5_delta','lost5_delta','tail_delta','tail_ap','dd_err']]
for k in [0,1]:
 d=A.parent/'P288/rank288a'/str(k);m,y,x=read(d);p=A.parent/'P290'/str(k);r=np.load(p/'depth.npz')['r'];f=A/f'{k}.npz';path=f'/kaggle/working/depth290a/{k}/'
 for _ in range(10):
  if f.exists():break
  s=remote(f"print(Path('{path}read292.log').read_text()[-450:])");print(s,flush=True)
  if 'Error' in s:raise RuntimeError(s)
  if 'done' in s:get(path+'read292.npz',f);break
  time.sleep(15)
 u=np.load(f);assert np.array_equal(y,u['y']);v=u['x'].astype('f8')*100;base=v[:,0];err=abs(base-x[:,0]).mean();assert err<.03
 for i,n in enumerate(['DD','native','pre_mlp12']):
  a=r[:,0];b=r[:,i];z=v[:,i]-base;gain=(a>5)&(b<=5);loss=(a>0)&(a<=5)&(b>5);tail=a>512
  row=[k+1,n,v[:,i].mean(),*ci(z,y),sum(gain),sum(loss),z[gain].sum()/len(y),z[loss].sum()/len(y),z[tail].sum()/len(y),v[tail,i].mean(),err];rows.append(row);print(n,np.round(row[2:],4))
table(A/'readouts.csv',rows)
