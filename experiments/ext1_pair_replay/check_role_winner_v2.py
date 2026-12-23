import ast,torch,numpy as np
from pathlib import Path
f=Path(__file__).with_name('role_winner_v2.py');t=ast.parse(f.read_text(encoding='utf8'));t.body=[n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='summarize'];ns={'torch':torch};exec(compile(t,str(f),'exec'),ns)
R=np.random.default_rng(42);torch.set_num_threads(1)
for L in range(3,40):
 Y=R.random((21,L))<.25;Y[:,1]=True;D=R.integers(-1,4,Y.shape);W=R.integers(4,size=(21,1));G=R.integers(4,size=Y.shape)
 A=ns['summarize'](*map(torch.as_tensor,[Y,D,W,G])).numpy()
 for a,y,d,(w,),g in zip(A,Y,D,W,G):
  v=np.zeros(20);u=[]
  for i in np.where(y)[0]:
   h=0
   for j in np.where(~y[:i])[0]:
    x,z=d[i],d[j];idx=1 if x<0 and z<0 else 2 if z<0 else 3 if x<0 else 4 if x!=z else 5
    b=1/((i+1)*sum(y));v[0]+=b;v[idx]+=b;h+=idx!=5
    if x!=w and z!=w:v[idx+5]+=b
    for l,r in enumerate([i,j]):
     if d[r]>=0:v[11+l+2*int(d[r]==w)+4*int(d[r]==g[r])]+=b
   u.append(h)
  k=np.arange(1,len(u)+1);v[-1]=np.mean(k/(k+np.sort(u)))-1+v[0]
  np.testing.assert_allclose(a,v,atol=1e-12,rtol=0)
print('777 cases x 20 fields OK')
