from strokegrid_status import R,remote
import hashlib,json
src='''
from pathlib import Path
import numpy as np,hashlib,json
root=Path('/content/fp80_b32/patchstudy')
for j in '12':
 p=root/f'pair47_{j}.npz';z=np.load(p);ap=z['ap'].astype(float);fp=ap[:,0];y=z['y'];cos=z['cos']
 ix=np.argsort(-cos,kind='stable',axis=1)[:,:5];s=np.take_along_axis(ap[:,1:],ix,axis=1);d=s[:,0]-s[:,1]
 k=len(np.unique(y));w=np.random.default_rng(42).multinomial(k,np.ones(k)/k,10000)
 def stat(m):
  n=np.bincount(y[m],minlength=k);a=np.bincount(y[m&(d>0)],minlength=k)
  return [int(m.sum()),int(a.sum()),a.sum()/n.sum(),*np.quantile((w@a)/(w@n),[.025,.975]),np.abs(d[m]).mean()]
 out=dict(sha=hashlib.sha256(p.read_bytes()).hexdigest(),non_ties=stat(d!=0),gap10=stat(abs(d)>=10),one_wins=stat((s[:,0]>fp)!=(s[:,1]>fp)),both_directions=stat(((s[:,0]>fp)&(s[:,1]<=fp-10))|((s[:,1]>fp)&(s[:,0]<=fp-10))),cos_ties=int((np.take_along_axis(cos,ix[:,:1],1)==np.take_along_axis(cos,ix[:,1:2],1)).sum()))
 text=json.dumps(out);print('GAPDATA',j,hashlib.sha256(text.encode()).hexdigest(),text)
'''
result=remote('exec('+repr(src)+',{})','Within sketch nearest pair gap')
for line in result.splitlines():
 if not line.startswith('GAPDATA '):continue
 _,j,h,text=line.split(' ',3);assert hashlib.sha256(text.encode()).hexdigest()==h
 d=json.loads(text);comp=json.loads((R/f'pair47_curve_{j}.json').read_text());assert d['sha']==comp['sha']
 assert d['non_ties'][:2]==comp['first_second'][2::-2]
 dst=R/f'pair47_gap_{j}.json';v=json.dumps(d,indent=2);assert not dst.exists() or dst.read_text()==v
 dst.write_text(v);print(j,d)
for j in '12':assert (R/f'pair47_gap_{j}.json').is_file(),result[-500:]
