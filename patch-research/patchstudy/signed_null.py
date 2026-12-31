from send import run,R
src='''from pathlib import Path
import numpy as np,hashlib
r=Path('/content/fp80_b32/patchstudy')
for j in '12':
 path=r/f'anti_{j}.npz';assert hashlib.sha256(path.read_bytes()).hexdigest() in (r/'anti.log').read_text()
 z=np.load(path,allow_pickle=False);a=z['ap'].astype(float);f=a[:,0,None];p=a[:,58:]-f;n=a[:,9:58]-f;ls,g=np.unique(z['y'],return_inverse=True);k=len(ls);W=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000);u=np.arange(49);x=abs(u//7-3);y=abs(u%7-3)
 for name,b in [('all',x*0),('ring',np.maximum(x,y)),('symmetry',np.maximum(x,y)*4+np.minimum(x,y))]:
  hit=n>=10;loss=p<=-10;real=(hit&loss).sum(1);null=sum(loss[:,b==t].sum(1)*hit[:,b==t].mean(1) for t in np.unique(b));count=loss.sum(1);obs=100*real.sum()/count.sum();base=100*null.sum()/count.sum();ci=np.quantile(100*(W@np.bincount(g,weights=real-null))/(W@np.bincount(g,weights=count)),[.025,.975]);print(j,name,len(a),count.sum(),obs,base,obs-base,*ci,sep=',')'''
v=run(src,'Paired sign comparison by spatial group');print(v);assert len(v.strip().splitlines())==6
(R/'signed_null.csv').write_text('split,group,n,losses,actual_pct,control_pct,diff_pp,low,high\n'+v)
