import time
from audit import *
rows=[['split','measure','group','n','term','base','delta','lo','hi','won','C','up','down']]
for k in (0,1):
 f=A/f'{k}.npz'
 if not f.exists():
  from access import get,remote
  root=f'/kaggle/working/recovery351a/{k}/'
  for _ in range(30):
   log=remote(f"print(Path('{root}factor354.log').read_text()[-950:])")
   if 'done' in log or 'Error' in log:break
   time.sleep(5)
  print(k,log);assert 'done' in log;get(root+'p354.npz',f)
 z=np.load(f);old=np.load(A.parent/f'P353/{k}.npz');m,y,x=read(A.parent/f'P350/residual350a/{k}');assert np.array_equal(z['side'],old['side']) and np.array_equal(z['y'],y)
 r=np.load(A.parent/f'P289/{k}/rank289.npz')['q'][m['indices']];assert np.array_equal(z['w']<0,r<=0)
 print('absolute gap vs P353 mean / max',100*z['gap'].mean(0),100*z['gap'].max(0));assert z['gap'].mean()<0.0001
 for j,measure in enumerate(['AP','P100']):
  a,b,c,d,e=z['values'][:,:,j,:].astype(float).mean(1).T*100
  u=(b-a+d-c)/2;v=(c-a+d-b)/2;assert np.allclose(u+v,d-a)
  for group,mask in [('all',r==r),('covered',r>0),('hit',(r>0)&(r<=32)),('miss',r>32),('deep',r>512),('missing',r<=0)]:
   vals=[]
   for term,eff in [('both',d-a),('order',u),('shape',v),('contrast',b-c),('order_only',b-a),('shape_only',c-a),('top_swap',e-a),('beyond_top',b-e),('interaction',d+a-b-c)]:
    out=ci(eff[mask],y[mask]);rows.append([k+1,measure,group,mask.sum(),term,a[mask].mean(),*out]);vals.append(out[0])
   print(k+1,measure,group,mask.sum(),np.round(vals,3))
if len(rows)>1:table(A/'contrast.csv',rows)
