from audit import *
from access import get,remote
from time import sleep
rows=[['split','role','ap','ties_pct','delta_cos','lo','hi','wins','classes','up','down']];sub=[['split','k','count','pct_total','conditional_ap','outside_ap','modified']]
for k in (1,0):
 path=f'/kaggle/working/rank288a/{k}/';f=A/f'cos{k}.npz';j=A/f'end{k}.json'
 for _ in range(35):
  if j.exists() and f.exists():break
  log=remote(f"print(Path('{path}cos296.log').read_text()[-450:])");print(k,log.strip().splitlines()[-1],flush=True)
  if 'Error' in log or 'Traceback' in log:raise RuntimeError(log)
  if 'done' in log:get(path+'cos296.npz',f);get(path+'complete296.json',j);break
  sleep(19)
 m,y,X=read(A.parent/'P288/rank288a'/str(k));w=np.load(f);assert np.array_equal(y,w['y']);assert m['beta']==90
 r=np.load(A.parent/'P289'/str(k)/'rank289.npz')['q'];b=np.load(A.parent/'P294'/f'{k}.npz');refs=b['x'][:,list(b['r']).index(32)]*100
 a=dict(zip(w['tags'],w['x'].T.astype('f8')*100));s=json.loads(j.read_text());assert len(a)==13
 assert np.max(abs(a['dot']-X[:,0]))<1e-4 and np.max(abs(a['floor32dot']-refs))<1e-4
 for tag,tie in zip(a,w['ties']):
  ap=a[tag];assert abs(ap.mean()-s['scores'][tag])<1e-7;rows.append([k+1,tag,ap.mean(),tie*100,*ci(ap-a['cos'],y)]);print(k+1,tag,np.round(rows[-1][2:7],4))
 for n in [4,8,16,32,64]:
  g=(r>0)&(r<=n);sub.append([k+1,n,int(g.sum()),100*g.mean(),a['cos'][g].mean(),a['cos'][~g].mean(),s['details'][str(n)]])
  assert s['details'][str(n)]<=int((r>n).sum())
 table(A/'scores.csv',rows);table(A/'subsets.csv',sub)
