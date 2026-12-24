import numpy as np, pathlib, hashlib,json
out=[]
for dev in (0,1):
 f=pathlib.Path('/kaggle/working/visual107')/str(dev)/'image/full'
 meta=json.loads((f/'summary.json').read_bytes()); archive=f/'paired.npz'
 assert hashlib.sha256(archive.read_bytes()).hexdigest()==meta['paired_sha256']
 parts=sorted((f/'segments').glob('*.npz'))
 assert len(parts)==71
 with np.load(archive, allow_pickle=False) as z:
  fields=set(z.files)-{'classes','modes','pairs','pair_fields'}
  whole={k:z[k] for k in fields};cursor=0
  for pt in parts:
   r=json.loads(pt.with_suffix('.json').read_bytes())
   assert cursor==r['start'] and hashlib.sha256(pt.read_bytes()).hexdigest()==r['sha']
   with np.load(pt,allow_pickle=False) as part:
    assert set(part.files)==fields
    for k in part.files:np.testing.assert_array_equal(part[k],whole[k][cursor:r['stop']])
   for k in ['modes','pairs','classes','pair_fields']:assert z[k].tolist()==r[k]
   cursor=r['stop']
  assert cursor==meta['queries']
  out.append(dict(gpu=dev,sha=meta['paired_sha256'],n=cursor,fields=sorted(fields),parts=len(parts)))
print(json.dumps(out))