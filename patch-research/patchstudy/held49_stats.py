from pathlib import Path as _P49
import numpy as np, hashlib,json
_d49=_P49('/content/fp80_b32/patchstudy')
_log49=(_d49/'held49pilot.log').read_text();print(_log49[-720:])
if 'done 2' in _log49:
 def _get49(j):
  f=_d49/('held49pilot_'+j+'.npz');h=hashlib.sha256(f.read_bytes()).hexdigest();assert h in _log49
  z=np.load(f);a=z['a'].astype(float);y=z['y'];ids=z['ids'];assert a.shape==(1536,6) and np.isfinite(a).all()
  ref=np.load(_d49/('strokegrid_'+j+'.npz'));assert np.array_equal(y,ref['y'][ids]);mae=abs(a[:,0]-ref['ap'][ids,0]).mean()
  cl,ix=np.unique(y,return_inverse=True);k=len(cl);ix=ix.ravel();w=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000)
  def ci(d):
   num=np.bincount(ix,weights=d);q=np.quantile((w@num)/(w@np.bincount(ix)),[.025,.975]);return [float(d.mean()),*q.tolist(),int(sum(num>0))]
  fp,m,c,hit,lose,count=a.T
  return dict(split=j,classes=k,sha=h,n=len(a),map=a[:,:3].mean(0).tolist(),crossVmax=ci(c-m),crossVfp=ci(c-fp),maxVfp=ci(m-fp),mae=mae,top_possible=np.maximum.reduce([fp,m,c]).mean(),ties=float((count-hit-lose).sum()/count.sum()),pos=float((hit+.5*(count-hit-lose)).sum()/count.sum()))
 print('METRICS49',json.dumps([_get49(j) for j in '12']))