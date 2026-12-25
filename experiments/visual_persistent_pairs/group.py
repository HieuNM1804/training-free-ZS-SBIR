"""Reconstruct the P183 group for offline evaluation only."""
from pathlib import Path
import numpy as np, json,hashlib
r=Path('ket-qua/anh-anh');meta=json.loads((r/'P183/source.json').read_bytes());m=np.zeros(14179);seen=np.zeros(len(m));sha=lambda b:hashlib.sha256(b).hexdigest()
for n,h in meta['runs'].items():
 d=r/('P'+n);f=d/'validation.json';assert sha(f.read_bytes())==h
 for shard in json.loads(f.read_bytes())['shards']:
  k=shard['shard']
  for p,h0 in zip(sorted((d/'segments'/str(k)).glob('*.npz')),shard['segments'],strict=True):
   assert sha(p.read_bytes())==h0
   t=json.loads(p.with_suffix('.json').read_bytes());ix=slice(2*t['start']+k,2*t['stop']+k,2)
   with np.load(p)as x: m[ix]=np.maximum(m[ix],x['ap_all'].max(1))
   seen[ix]+=1
assert (seen==21).all() and (m<.5).sum()==2291
np.save(r/'P184/group.npy',m<.5)
