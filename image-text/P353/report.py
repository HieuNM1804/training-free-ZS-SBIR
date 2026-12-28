import time
from access import remote,get
from audit import *
for k in (0,1):
 d=f'/kaggle/working/recovery351a/{k}/';dst=A/f'{k}.npz'
 if not dst.exists():
  for wait in range(26):
   log=remote(f"print(Path('{d}factor353.log').read_text()[-950:])");
   if 'done' in log or 'Error' in log or 'Traceback' in log:break
   time.sleep(5)
  print(k,log)
  if 'done' not in log:continue
  get(d+'p353.npz',dst)
import csv
rows=[['split','scope','group','n','term','AP0','change','lo','hi','pos','C','gain','loss']]
for k in (0,1):
 if not (A/f'{k}.npz').is_file():continue
 p=A.parent/f'P350/residual350a/{k}';m,y,x=read(p);z=np.load(A/f'{k}.npz');assert np.array_equal(z['y'],y);sel=m['indices'];r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][sel];w=z['w'];print('max gap',100*z['gap'].max(),100*z['gap'].mean());assert np.array_equal(w<0,r<=0)
 for scope,s in [('full',slice(0,1)),('cross',slice(1,3))]:
  a,b,c,d=z['quad'][:,s,:].astype(float).mean(1).T*100;exact=z['exact'][:,s].astype(float).mean(1)*100;assert np.isfinite(d).all();name=((b-a)+(d-c))/2;rest=((c-a)+(d-b))/2;assert np.allclose(name+rest,d-a)
  for group,mask in [('all',r==r),('covered',r>0),('hit',(r>0)&(r<=32)),('miss',r>32),('deep',r>512),('missing',w<0)]:
   vals=[]
   for t,u in [('total',d-a),('name',name),('rest',rest),('fix_prob',c-a),('fix_rank',exact-a),('interaction',d+a-b-c)]:
    val=ci(u[mask],y[mask]);rows.append([k+1,scope,group,sum(mask),t,a[mask].mean(),*val]);vals.append(val[0])
   print(k+1,scope,group,sum(mask),np.round([a[mask].mean(),*vals],3))
if len(rows)>1:table(A/'contrast.csv',rows)
