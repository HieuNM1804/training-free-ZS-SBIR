from audit import *
from access import get, remote
import time
root=A/'rank288a'
for _ in range(16):
 s=remote('''for j in range(2):
 p=Path('/kaggle/working/rank288a')/str(j);print(j,(p/'eval.log').read_text()[-50:],(p/'single.log').read_text()[-130:],'finished' if (p/'single.json').exists() else 'running')''');print(time.ctime(),s,flush=True)
 if 'Error' in s or s.count('finished')==2:break
 time.sleep(48)
if not (root/'0'/'checksums.json').exists():
 from pull import pull
 pull('rank288a')
rows=[['split','variant','nseeds','mean','sd','min','max','delta','low','high','won','classes']];raw=[['split','variant','value']]
for k in range(2):
 d=root/str(k);m,y,x=read(d);ref,v,b=read(A.parent/'P249'/'med249a'/str(k));assert np.array_equal(y,v) and all(m[l]==ref[l] for l in ('model','qsha','psha','gallery','n','nq','names'))
 print('drift',k,abs((x[:,0]-b[:,4,0]).mean()),m['ranks']);assert abs((x[:,0]-b[:,4,0]).mean())<.005
 for f in ['single.json','single.npz']:
  if not (d/f).exists():get('/kaggle/working/rank288a/'+str(k)+'/'+f,d/f)
 t=json.loads((d/'single.json').read_text());z=np.load(d/'single.npz');assert np.array_equal(z['y'],y)
 values={**m['scores'],**t['scores']};x=np.column_stack((x,z['x'].astype('f8')*100));assert np.allclose(x.mean(0),list(values.values()),rtol=0,atol=1.e-6)
 for name,val in values.items():raw.append([k+1,name,val])
 for role in ('DD','sketch','photo','fixed','all','fixed_miss','all_miss'):
  a=x[:,[i for i,r in enumerate(values) if r.rstrip('0123456789')==role]];u=a.mean(0);r=[k+1,role,len(u),u.mean(),u.std(ddof=1) if len(u)>1 else 0,min(u),max(u),*ci(a.mean(1)-x[:,0],y)[:5]];rows.append(r);print(k+1,role,np.round(r[2:],4))
table(A/'scores.csv',rows);table(A/'raw.csv',raw)
