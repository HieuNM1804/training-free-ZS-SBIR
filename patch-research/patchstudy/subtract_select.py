from send import run,R
from pathlib import Path
code='''import numpy as np,hashlib
from pathlib import Path as _ps
def _pickneg(j):
 d=_ps('/content/fp80_b32/patchstudy');p=d/f'anti_{j}.npz';assert hashlib.sha256(p.read_bytes()).hexdigest() in (d/'anti.log').read_text()
 z=np.load(p);idx=np.arange(49);rim=(abs(idx//7-3)==3)|(abs(idx%7-3)==3);s,t,w=np.split(z['extra'].astype(float),3,axis=1);idx=np.arange(len(s));a=z['ap'].astype(float);f=a[:,0];b=a[:,2];n=a[:,9:58];pos=a[:,58:];g=np.unique(z['y'],return_inverse=True)[1];k=g.max()+1;W=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000);den=W@np.bincount(g)
 def row(name,v):
  diff=v-f;ci=np.quantile(W@np.bincount(g,weights=diff)/den,[.025,.975]);print(j,name,len(v),v.mean(),diff.mean(),(v-b).mean(),(diff>=10).sum(),(diff<=-10).sum(),*ci,sep=',')
 row('mean_rim',b);row('random_mean',n.mean(1));row('random_pos',pos.mean(1));row('random_rim',n[:,rim].mean(1))
 for name,q in [('contrast',t-s),('typical',t),('opposite',-s),('ignored',-w),('conflict',t*w),('margin',t-s-(1-t*t)**2)]:
  for side,mask in [('any',True),('rim',rim),('inner',~rim)]:
   i=np.where(mask,q,-np.inf).argmax(1);row(name+'_'+side,n[idx,i])
for _j in '12':_pickneg(_j)'''
out=run(code,'Select subtraction references');assert len(out.strip().splitlines())==44,out[:200];(R/'subtract_select.csv').write_text('split,key,n,mAP,gain,vs_rim,up10,down10,low,high\n'+out);print(out)
