from send import run,R
src='''from pathlib import Path as _pr
import numpy as np,hashlib
_pdir=_pr('/content/fp80_b32/patchstudy');_flog=(_pdir/'anti.log').read_text()
if 'DONE' not in _flog:print(_flog[-1000:])
else:
 def _counter(j):
  path=_pdir/('anti_'+j+'.npz');assert hashlib.sha256(path.read_bytes()).hexdigest() in _flog
  z=np.load(path);a=z['ap'].astype(float);assert a.shape==(1536,107);f=a[:,0];b=a[:,2];idx=np.arange(49);rim=(abs(idx//7-3)==3)|(abs(idx%7-3)==3)
  for name,x in [(str(z['names'][i]),a[:,i:i+1]) for i in range(9)]+[('subtract',a[:,9:58]),('add',a[:,58:]),('negative_rim',a[:,9:58][:,rim]),('negative_inner',a[:,9:58][:,~rim])]:
   print(j,name,len(x),x.shape[1],x.mean(),x.mean(0).max(),np.maximum(x.max(1),f).mean(),(x>f[:,None]).mean(),(x>b[:,None]).mean(),((x>=f[:,None]+10).any(1)).mean(),((x>=b[:,None]+10).any(1)).mean(),sep=',')
  m=np.load(_pdir/('occupancy_'+j+'.npz'));assert m['extra'][:,0].max()<1.e-5
 for j in '12':_counter(j)'''
out=run(src,'Counterevidence in patch values');print(out)
if len(out.strip().splitlines())==26:(R/'anti_summary.csv').write_text('split,key,n,count,mean,fixed_best,oracle_with_FP,pct_above_fp_fraction,pct_above_rim_fraction,any_gain10_fp,any_gain10_rim\n'+out)
