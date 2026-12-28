"""Compare complete locked-reference and diagnostic tables per sketch, read only."""
from pathlib import Path as P
import numpy as np, hashlib,json
w=P(__file__).resolve().parents[2]/'.method-worktrees';d=P('docs/results/one-sketch')
ref=w/'stroke-cut-phase'/d/'sq_go32'
paths={'86':w/'shared-prompt-error'/d/'sq_go86','88':w/'photo-phase-exchange'/d/'sq_go88/out'}
for i in (0,1):paths['87g'+str(i)]=w/'paired-context-prompts'/d/f'sq_go87/diagnostic/g{i}/full'
def load(p):
 read=lambda nm:json.loads((p/nm).read_bytes());sha=lambda raw:hashlib.sha256(raw).hexdigest()
 m=read('summary.json');a=p/'paired.npz';assert sha(a.read_bytes())==m['paired_sha256']
 with np.load(a,allow_pickle=False) as f:z={k:f[k] for k in ('sketches','modes','classes','class_ids','ap_all','hits200','p100','ap200')}
 assert len(set(z['sketches']))==14179 and set(z['class_ids'])==set(range(25))
 assert sha(chr(10).join(z['sketches']).encode())==m['query_ids_sha256']
 return m,z,read('first.json')
def compare(x,y):
 m,a,f=x;n,b,g=y
 for k in ('seed','split','metric_device','gallery_rgb_sha256','query_ids_sha256','queries','ties'):assert m[k]==n[k],k
 assert m['worker']['checkpoint']==n['worker']['checkpoint']
 for k in ('classes','sketches','class_ids'):np.testing.assert_array_equal(a[k],b[k])
 for mode in ('CLIP','Z'):
  print(mode,'first', {k:f[mode][k]==g[mode][k] for k in f[mode]})
  for k in ('ap_all','hits200','p100','ap200'):
   col=lambda z:z[k][:,list(z['modes']).index(mode)].astype(float)
   r,t=col(a),col(b);assert np.isfinite(t).all();u=t-r
   print(k,'P32',r.mean(),'new',t.mean(),'N unequal',np.count_nonzero(u),'max abs',np.abs(u).max(),'delta',u.mean())
if __name__=='__main__':
 x=load(ref)
 for key,path in paths.items():
  print(key)
  if (path/'summary.json').exists():compare(x,load(path))
  else:print('pending')
