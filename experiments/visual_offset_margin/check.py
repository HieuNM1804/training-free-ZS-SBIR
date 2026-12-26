"""Paired audit of the class margin before score rounding. No feature extraction."""
from pathlib import Path
import json,hashlib
import numpy as np
D=Path('ket-qua/anh-anh');P=D/'P221'
rd=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
W=np.random.default_rng(42).multinomial(25,[.04]*25,size=10000)
J={'P205':{'FP':'RFP RL PL BothL'},'P207':{'native':'NativeOff NativePOff NativeQOff CLIP','text':'TextOff TextPOff TextQOff TextNative','route':'PhotoNoL Reverse Best202 SketchOn'}}

def collect(t):
 d=D/t;v=rd(d/'validation.json');assert v['baseline_exact'] and v['N']==14179 and sha(d/'visual.tgz')==v['bundle']
 Q=[];Y=[];A=[];modes=None
 for g in v['shards']:
  files=sorted((d/'segments'/str(g['shard'])).glob('*.npz'))
  assert len(files)==len(g['segments'])==71 and g['exit']==0
  for f,h in zip(files,g['segments']):
   m=rd(f.with_suffix('.json'));assert sha(f)==m['sha']==h and m['gallery_sha']==v['gallery']
   if modes is None:modes=m['modes']
   assert modes==m['modes']
   with np.load(f)as z:
    Q.extend(z['sketches']);Y.extend(z['class_ids']);x=z['path_data'];A.append(x)
    np.testing.assert_allclose(x[:,0]+0.,x[:,3]+x[:,4],rtol=2e-6,atol=2e-7)
    np.testing.assert_allclose(x[:,:3,0,0].sum(1),1-z['ap_all'][:,0],rtol=0,atol=5e-7)
 assert len(Q)==len(set(Q))==14179 and len(set(Y))==25
 a=np.concatenate(A);assert np.isfinite(a).all()
 return Q,Y,v['gallery'],modes,a

def estimate(y,x,n):
 u=np.bincount(y,weights=x);v=np.bincount(y,weights=n);assert v.min()>0
 ci=np.quantile((W@u)/(W@v),[.025,.975]);up=int(sum(u>0));down=int(sum(u<0))
 return dict(avg=float(u.sum()/v.sum()),ci=ci.tolist(),classes=(u/v).tolist(),up=up,down=down,den=float(v.sum()),positive=bool(ci[0]>0 and up>=17),negative=bool(ci[1]<0 and down>=17))

def main():
 out=dict(plan=sha(P/'plan.md'),code=sha(Path(__file__)))
 for t,tests in J.items():
  q,y,g,m,x=collect(t);out[t]=sha(D/t/'validation.json')
  if t=='P205':base=q,y,g,x[:,:,:2]
  assert (q,y,g)==base[:3];np.testing.assert_array_equal(base[3],x[:,:,:2])
  for name,keys in tests.items():
   a=x[:,:,[m.index(k)for k in keys.split()]];row={};out[name]=row
   for tag,i,j in [('all',5,0),('hard',0,3),('wins',0,1),('deep',3,3),('deepwins',3,1),('rest',4,3),('restwins',4,1)]:
    den=np.ones(len(q)) if i==5 else a[:,i,0,0]
    if i!=5:np.testing.assert_array_equal(a[:,i,:,0],np.tile(den[:,None],(1,4)))
    cols=a[:,i,:,j];B,Q,L,S=cols.T
    r=dict(states=(cols.sum(0)/den.sum()).tolist());row[tag]=r
    for k,z in [('D',(S-L)-(Q-B)),('off',L-S),('off_no_photo',B-Q),('off_photo',Q-S)]:r[k]=estimate(y,z,den)
    if tag in ('all','hard','wins','deep','deepwins'):
     print(name,tag,*[('%s %+.6f [%+.6f,%+.6f] %d'%(k,r[k]['avg'],*r[k]['ci'],r[k]['up']))for k in ('D','off')])
   row['H1']=row['all']['D']['positive'] and row['hard']['D']['negative']
   row['H2']=row['hard']['off']['positive'] and row['wins']['off']['positive']
 f=P/'decision.json';b=(json.dumps(out,indent=1,allow_nan=False)+'\n').encode()
 if f.exists():assert f.read_bytes()==b
 else:f.write_bytes(b)
if __name__=='__main__':main()
