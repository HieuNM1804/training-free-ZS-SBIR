from send import run,R
import json,csv
code='''from pathlib import Path
import numpy as np,hashlib,json
res=[]
for j in '12':
 r=Path('/content/fp80_b32/patchstudy');p=r/('profile49_'+j+'.npz');assert hashlib.sha256(p.read_bytes()).hexdigest() in (r/'profile49.log').read_text()
 z=np.load(p);x=z['ap'].astype(float);a,b,c,d,h,t,u=z['x'].transpose(1,0,2).astype(float);v=x[:,1:];top=v.max(1);w=v==top[:,None];n=w.sum(1);second=np.where(w,-np.inf,v).max(1);m=(n==1)&(top-x[:,0]>=10);runner=v==second[:,None];runner=runner/runner.sum(1,keepdims=True).clip(1)
 i=np.arange(49);dist=np.maximum(abs(i//7-3),abs(i%7-3));k,g=np.unique(z['y'][m],return_inverse=True);K=len(k);W=np.random.default_rng(42).multinomial(K,np.full(K,1/K),10000);den=W@np.bincount(g)
 for label,raw in [('ink',b),('notblank',b>=.001),('att',a),('cos',c),('norm',d),('residual',u),('head5',h),('head1',t),('center9',dist<=1),('AP',v)]:
  q=np.broadcast_to(raw,v.shape);best=(q*w).sum(1);rmean=(q*runner).sum(1);diff=best[m]-rmean[m];s=((q<best[:,None])+.5*(q==best[:,None]));prob=(s*runner).sum(1)[m];ci=np.quantile(W@np.bincount(g,weights=prob)/den,[.025,.975]);res.append([j,label,len(diff),best[m].mean(),rmean[m].mean(),diff.mean(),prob.mean(),*ci,np.median(diff)])
print('PAIR'+json.dumps(res))'''
out=run(code,'Winner and runner-up on the same sketch');assert 'PAIR' in out,out[:300];rows=json.loads(out.split('PAIR')[-1]);assert len(rows)==20
with (R/'profile_runnerup.csv').open('w',newline='') as f:
 wr=csv.writer(f);wr.writerow('split feature n winner runner mean_difference prob_win prob_low prob_high median_difference'.split());wr.writerows(rows)
for j,label,n,*nums in rows:print(j,label,n,*[round(x,4) for x in nums])
