from pathlib import Path
import sys,numpy as np,json,hashlib,torch as t
out=Path('split'+sys.argv[1]);sys.path.insert(0,'image')
sys.path.insert(0,'image/audit')
exec(Path('image/run.py').read_text().split('from launch import')[0])
a=np.load(out/'frozen.npz');y=a['y'];n=len(y);c=n//40
assert hashlib.sha256((out/'frozen.npz').read_bytes()).hexdigest()==json.loads((out/f'{n:05}.json').read_bytes())['input_sha']
ix=np.stack([np.flatnonzero(y==j) for j in range(c)])
Q=ix[:,:12];P=ix[:,12:]; assert len(np.unique(a['src']))==n
outcomes=[]
for h in range(4):
 s=a['scores'][:,h].astype(float)
 if h==3:s=np.log(s.clip(1e-35))
 per=[]
 for i in range(c):
  pairs=[]
  for j in range(c):
   if i==j:continue
   def d(q):return s[q][:,P[i],None]-s[q][:,None,P[j]]
   x=d(Q[i]);z=-d(Q[j]);D=d(np.setdiff1d(Q.ravel(),np.r_[Q[i],Q[j]]));u=x[:,None]+z[None,:]
   wrong=x[:,None]<0;good=u>0
   bias=D.mean(0);ind=D[::2].mean(0);other=D[1::2].mean(0)
   level=(x.mean(0)-z.mean(0))/2
   avg=lambda f:np.mean(f)*100
   pairs.append([avg(wrong),avg(wrong&good),avg(wrong&(z[None,:]<0)),avg(good),avg((x[:,None]>0)&(z[None,:]>0)),avg(x-bias<0),avg(x+bias<0),avg(ind*other>0),avg(bias*level>0),avg((x<0)&(x-bias>0)),avg((x>0)&(x-bias<0))])
  per.append(pairs)
 outcomes.append(per)
np.savez_compressed(out/'quartet.npz',v=outcomes)
