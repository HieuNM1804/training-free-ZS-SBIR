from audit import *
from access import remote,get
import time,subprocess
for k in (0,1):
 root=f'/kaggle/working/offset368a/{k}'
 for _ in range(50):
  x=remote(f"print((Path('{root}')/'encoded.json').exists(),(Path('{root}')/'log').read_text()[-420:])")
  if 'True ' in x or 'Error' in x: break
  time.sleep(4)
 print(k,x);assert 'True ' in x;get(root+'/encoded.json',A/f'encoded{k}.json')
for f in ['launch.py','fetch.py','report.py']:subprocess.run([sys.executable,'-Bu',str(A/f)],check=True)
rows=[['ext','measure','mean','lo','hi','wins','C','up','down']]
for k in (0,1):
 z=np.load(A/f'{k}.npz'); y=z['y'];r=z['distance'];s=z['scores'][:,k].astype(float)*100;d=s[:,1]-s[:,0];h=np.zeros(len(y),bool)
 for c in np.unique(y):
  i=np.where(y==c)[0];h[i[r[i].argsort()[20:]]]=True
 for name,x in [('far',d[h]),('near',d[~h]),('diff',2*d*(2*h.astype(float)-1)),('base_far_near',2*s[:,0]*(2*h.astype(float)-1))]:
  yy=y[h] if name=='far' else y[~h] if name=='near' else y
  val=ci(x,yy);rows.append([k+1,name,*val]);print(k+1,name,np.round(val[:3],4))
 print('rel',z['gain'].mean(0))
table(A/'spatial.csv',rows)
